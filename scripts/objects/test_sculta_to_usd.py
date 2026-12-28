"""CPU unit and integration tests for scripts/objects/sculta_to_usd.py."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.objects import object_names, sculta_to_usd as s2u

ROOT = Path(__file__).resolve().parents[2]
BASKET_RECIPE = ROOT / "scripts/objects/sculta_recipes/basket_00000.sculta"
BASKET_SPEC = ROOT / "real2sim/objects/Rigid/basket/00000/spec.json"
CUP_RECIPE = ROOT / "scripts/objects/sculta_recipes/ceramic_cup_00000.sculta"
CUP_SPEC = ROOT / "real2sim/objects/Rigid/ceramic_cup/00000/spec.json"


def _has_sculta_cli() -> bool:
    try:
        cmd = s2u.resolve_sculta_cmd()
        p = subprocess.run([*cmd, "--version"], capture_output=True, text=True, timeout=15, check=False)
        return p.returncode == 0
    except Exception:
        return False


HAS_SCULTA = _has_sculta_cli()


def _make_box_glb(
    path: Path,
    size_yup: tuple[float, float, float] = (0.10, 0.04, 0.06),
    offset_yup: tuple[float, float, float] = (0.0, 0.02, 0.0),
    *,
    name: str = "body",
    transmission: float = 0.0,
    alpha: float = 1.0,
    scale_node: list[float] | None = None,
) -> Path:
    """Write a minimal valid binary GLB containing a single closed box in glTF Y-up space."""
    sx, sy, sz = (v / 2.0 for v in size_yup)
    ox, oy, oz = offset_yup
    pts = np.array(
        [
            [ox - sx, oy - sy, oz - sz],
            [ox + sx, oy - sy, oz - sz],
            [ox + sx, oy + sy, oz - sz],
            [ox - sx, oy + sy, oz - sz],
            [ox - sx, oy - sy, oz + sz],
            [ox + sx, oy - sy, oz + sz],
            [ox + sx, oy + sy, oz + sz],
            [ox - sx, oy + sy, oz + sz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.uint16,
    )
    pos_bytes = pts.tobytes()
    idx_bytes = tris.tobytes()
    blob = bytearray(pos_bytes)
    while len(blob) % 4:
        blob.append(0)
    idx_off = len(blob)
    blob.extend(idx_bytes)
    while len(blob) % 4:
        blob.append(0)

    mat: dict = {
        "name": "TestMat",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.5, 0.3, 0.2, alpha],
            "roughnessFactor": 0.2,
            "metallicFactor": 0.0,
        },
    }
    if transmission > 0:
        mat["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": transmission}}

    node: dict = {"name": name, "mesh": 0}
    if scale_node is not None:
        node["scale"] = scale_node

    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [mat],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pts),
                "type": "VEC3",
                "min": pts.min(axis=0).tolist(),
                "max": pts.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5123, "count": tris.size, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes)},
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    jbytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4:
        jbytes += b" "
    body = (
        struct.pack("<II", len(jbytes), s2u.GLB_CHUNK_JSON)
        + jbytes
        + struct.pack("<II", len(blob), s2u.GLB_CHUNK_BIN)
        + bytes(blob)
    )
    glb = struct.pack("<III", s2u.GLB_MAGIC, 2, 12 + len(body)) + body
    path.write_bytes(glb)
    return path


class GlbAndSpecTests(unittest.TestCase):
    def test_glb_yup_to_zup_and_primary_model_ordering(self):
        with tempfile.TemporaryDirectory() as td:
            glb = _make_box_glb(
                Path(td) / "b.glb", size_yup=(0.10, 0.04, 0.06), offset_yup=(0.05, 0.02, -0.03), name="custom_box"
            )
            parts = s2u.load_glb(glb)
            self.assertEqual(list(parts.keys()), ["model"])
            pts = parts["model"].points
            # glTF (x, y, z) -> Z-up (x, -z, y): x in [0, 0.10], y in [0, 0.06], z in [0, 0.04]
            np.testing.assert_allclose(pts.min(axis=0), [0.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(pts.max(axis=0), [0.10, 0.06, 0.04], atol=1e-6)
            self.assertGreater(s2u.signed_volume(pts, parts["model"].triangles), 0.0)

    def test_glb_negative_scale_flips_winding_to_positive_volume(self):
        with tempfile.TemporaryDirectory() as td:
            glb = _make_box_glb(Path(td) / "mir.glb", scale_node=[-1.0, 1.0, 1.0])
            parts = s2u.load_glb(glb)
            self.assertGreater(s2u.signed_volume(parts["model"].points, parts["model"].triangles), 0.0)

    def test_glb_error_handling(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.glb"
            bad.write_bytes(b"NOTAGLB12345678")
            with self.assertRaisesRegex(ValueError, "magic"):
                s2u.load_glb(bad)
            short = Path(td) / "short.glb"
            short.write_bytes(b"glTF")
            with self.assertRaisesRegex(ValueError, "shorter"):
                s2u.load_glb(short)

    def test_parse_spec_dimensions_chinese_and_dict(self):
        d1 = s2u.parse_spec_dimensions_mm("长35.8cm，宽25.3cm，高9.6cm")
        self.assertEqual(d1, {"长": 358.0, "宽": 253.0, "高": 96.0})
        d2 = s2u.parse_spec_dimensions_mm("杯口外径73.1mm，杯底58.4mm，杯高92mm")
        self.assertEqual(d2, {"杯口外径": 73.1, "杯底": 58.4, "杯高": 92.0})
        d3 = s2u.parse_spec_dimensions_mm({"length": 120.5, "height": "8.5 cm"})
        self.assertEqual(d3, {"length": 120.5, "height": 85.0})

    def test_measurements_tolerance_gate(self):
        self.assertEqual(s2u.check_measurements_tolerance({"长": 359.0, "高": 97.5}, {"长": 358.0, "高": 96.0}), [])
        errs = s2u.check_measurements_tolerance({"长": 370.0, "高": 96.0}, {"长": 358.0, "高": 96.0})
        self.assertEqual(len(errs), 1)
        self.assertIn("长", errs[0])

    def test_compute_measurements_english_length_width_height_not_hijacked_by_h(self):
        with tempfile.TemporaryDirectory() as td:
            # Z-up box: x=100mm, y=60mm, z=40mm (glTF Y-up size=(0.10, 0.04, 0.06))
            glb = _make_box_glb(Path(td) / "b.glb", size_yup=(0.10, 0.04, 0.06))
            parts = s2u.load_glb(glb)
            spec_dims = {"length": 100.0, "width": 60.0, "height": 40.0}
            got = s2u.compute_measurements_mm(parts, spec_dims)
            self.assertEqual(got, {"length": 100.0, "width": 60.0, "height": 40.0})

    def test_compute_measurements_part_prefix_disambiguates_reserved_part_names(self):
        with tempfile.TemporaryDirectory() as td:
            glb = _make_box_glb(Path(td) / "b.glb", size_yup=(0.10, 0.04, 0.06))
            parts = s2u.load_glb(glb)
            # Add a small secondary part literally named "all" (collides with built-in "all_x")
            pts_small = np.array(
                [[x, y, z] for x in (0.0, 0.012) for y in (0.0, 0.008) for z in (0.0, 0.005)],
                dtype=np.float64,
            )
            parts["all"] = s2u.PartMesh(
                name="all",
                points=pts_small,
                triangles=parts["model"].triangles,
                normals=None,
                uv=None,
                material=s2u.MaterialSpec("Sub"),
            )
            got = s2u.compute_measurements_mm(
                parts,
                {},
                measure_map={
                    "assembly_w": "all_x",
                    "part_all_w": "part:all_x",
                    "part_all_h": "part:all_z",
                },
            )
            self.assertEqual(got, {"assembly_w": 100.0, "part_all_w": 12.0, "part_all_h": 5.0})

    def test_inverted_winding_mesh_also_flips_normals_outward(self):
        with tempfile.TemporaryDirectory() as td:
            glb = _make_box_glb(Path(td) / "b.glb", size_yup=(0.10, 0.04, 0.06))
            parts = s2u.load_glb(glb)
            pm = parts["model"]
            # Invert triangles AND supply inward-pointing vertex normals matching the inverted mesh
            inv_tris = pm.triangles[:, [0, 2, 1]]
            inward_nrm = -(pm.points - pm.points.mean(axis=0))
            inward_nrm = inward_nrm / np.linalg.norm(inward_nrm, axis=1, keepdims=True)
            parts["model"] = s2u.PartMesh(
                name="model",
                points=pm.points,
                triangles=inv_tris,
                normals=inward_nrm,
                uv=None,
                material=pm.material,
            )
            hulls, _, _ = s2u.build_collision_hulls(parts, mode="solid")
            usdz = Path(td) / "inv.usdz"
            s2u.write_rigid_usdz(usdz, parts, hulls)
            st = Usd.Stage.Open(str(usdz))
            m = UsdGeom.Mesh(st.GetPrimAtPath("/root/visual/model"))
            pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
            nrms = np.asarray(m.GetNormalsAttr().Get(), dtype=np.float64)
            outward_dir = pts - pts.mean(axis=0)
            # Normals should point outward (positive dot with radial vector from center)
            self.assertGreater(float(np.mean(np.einsum("ij,ij->i", nrms, outward_dir))), 0.0)


class PhysXColliderAndMaterialTests(unittest.TestCase):
    def test_cap_hull_vertices_strictly_respects_64_limit_and_flat_bottom(self):
        # 200-point cylinder with a slightly noisy bottom ring inside the 1.5 mm PhysX band
        rng = np.random.default_rng(42)
        ang = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        bot = np.column_stack([0.04 * np.cos(ang), 0.04 * np.sin(ang), np.zeros(100)])
        bad_band = np.column_stack([0.041 * np.cos(ang), 0.041 * np.sin(ang), np.full(100, 0.0005)])
        top = np.column_stack([0.05 * np.cos(ang), 0.05 * np.sin(ang), np.full(100, 0.09)])
        mid = rng.normal(0.0, 0.03, size=(50, 3))
        mid[:, 2] = rng.uniform(0.01, 0.08, size=50)
        pts = np.vstack([bot, bad_band, top, mid])
        capped = s2u.cap_hull_vertices(pts, max_verts=s2u.HULL_MAX_VERTS, z_floor=0.0)
        self.assertLessEqual(len(capped), 64)
        dz = capped[:, 2] - 0.0
        self.assertFalse(np.any((dz > 1e-6) & (dz < s2u.FLAT_BOTTOM_TOL - 1e-9)))
        self.assertGreaterEqual(int(np.sum(np.abs(dz) <= 1e-6)), 3)

    def test_verify_hulls_catches_plane_tolerance_and_cavity_intrusion(self):
        # 1. Plane tolerance violation at z = 0.0006 m
        bad_hull = np.array(
            [
                [-0.05, -0.05, 0.0],
                [0.05, -0.05, 0.0],
                [0.05, 0.05, 0.0],
                [-0.05, 0.05, 0.0006],
                [-0.05, -0.05, 0.05],
                [0.05, -0.05, 0.05],
                [0.05, 0.05, 0.05],
                [-0.05, 0.05, 0.05],
            ]
        )
        with self.assertRaisesRegex(ValueError, "plane tolerance"):
            s2u.verify_hulls([bad_hull], z_floor=0.0)

        # 2. Cavity intrusion check
        solid_box = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0.0, 0.05)])
        probe = np.array([[0.0, 0.0, 0.025]])
        with self.assertRaisesRegex(ValueError, "intrudes into hollow cavity"):
            s2u.verify_hulls([solid_box], z_floor=0.0, cavity_probes=probe)

    def test_mdl_shader_selection_pbr_surface_glass(self):
        with tempfile.TemporaryDirectory() as td:
            for transmission, expected_mdl in ((0.0, "OmniPBR"), (0.35, "OmniSurface"), (0.85, "OmniGlass")):
                glb = _make_box_glb(Path(td) / f"m_{expected_mdl}.glb", transmission=transmission)
                parts = s2u.load_glb(glb)
                hulls, _, _ = s2u.build_collision_hulls(parts, mode="solid")
                usdz = Path(td) / f"{expected_mdl}.usdz"
                s2u.write_rigid_usdz(usdz, parts, hulls)
                st = Usd.Stage.Open(str(usdz))
                sh = UsdShade.Shader(st.GetPrimAtPath("/root/_materials/TestMat/Shader"))
                self.assertEqual(sh.GetSourceAssetSubIdentifier("mdl"), expected_mdl)
                pv = UsdShade.Shader(st.GetPrimAtPath("/root/_materials/TestMat/Preview"))
                self.assertEqual(pv.GetIdAttr().Get(), "UsdPreviewSurface")

    def test_validate_rigid_asset_catches_broken_usd(self):
        with tempfile.TemporaryDirectory() as td:
            asset = Path(td) / "bad/00000"
            asset.mkdir(parents=True)
            # Missing files -> fails cleanly
            res = s2u.validate_rigid_asset(asset)
            self.assertFalse(res["ok"])
            self.assertTrue(any("Missing required file" in e for e in res["errors"]))

            # Stage with wrong defaultPrim and wrong first visual mesh name
            usdc = Path(td) / "object.usdc"
            st = Usd.Stage.CreateNew(str(usdc))
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)  # wrong axis
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            root = UsdGeom.Xform.Define(st, "/root")
            st.SetDefaultPrim(root.GetPrim())
            m = UsdGeom.Mesh.Define(st, "/root/visual/not_model")
            m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
            m.CreateFaceVertexCountsAttr([3])
            m.CreateFaceVertexIndicesAttr([0, 1, 2])
            st.Save()
            zw = (getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter).CreateNew(str(asset / "object.usdz"))
            zw.AddFile(str(usdc), "object.usdc")
            zw.Save()
            (asset / "metadata.json").write_text(json.dumps({"physics": {"mass": 0.1, "size": [1, 1, 1]}}))
            (asset / "description.json").write_text(json.dumps({"uuid": "x"}))
            res2 = s2u.validate_rigid_asset(asset)
            self.assertFalse(res2["ok"])
            self.assertTrue(any("upAxis" in e for e in res2["errors"]))
            self.assertTrue(any("/root/visual/model" in e for e in res2["errors"]))
            self.assertTrue(any("RigidBodyAPI" in e for e in res2["errors"]))

    def test_validate_rigid_asset_catches_phantom_and_missing_colliders(self):
        with tempfile.TemporaryDirectory() as td:
            glb = _make_box_glb(Path(td) / "b.glb", size_yup=(0.10, 0.04, 0.06))
            parts = s2u.load_glb(glb)
            # Center parts at origin
            every = parts["model"].points
            shift = -(every.min(axis=0) + every.max(axis=0)) / 2.0
            pm = parts["model"]
            centered = {
                "model": s2u.PartMesh(
                    name="model",
                    points=pm.points + shift,
                    triangles=pm.triangles,
                    normals=pm.normals,
                    uv=pm.uv,
                    material=pm.material,
                )
            }
            meta = s2u.build_metadata("test-uid", centered, 0.1, {"x_mm": 100.0, "y_mm": 60.0, "z_mm": 40.0})
            desc = {"uuid": "test-uid", "names": {"en": ["box"], "zh": ["盒"]}}

            # 1. Phantom collider protruding 50 mm past -X visual edge
            phantom_dir = Path(td) / "phantom/00000"
            phantom_dir.mkdir(parents=True)
            bad_hull = centered["model"].points.copy()
            bad_hull[bad_hull[:, 0] < 0, 0] -= 0.050
            s2u.write_rigid_usdz(phantom_dir / "object.usdz", centered, [bad_hull])
            (phantom_dir / "metadata.json").write_text(json.dumps(meta))
            (phantom_dir / "description.json").write_text(json.dumps(desc))
            res_p = s2u.validate_rigid_asset(phantom_dir)
            self.assertFalse(res_p["ok"])
            self.assertTrue(any("protrudes beyond visual bbox" in e for e in res_p["errors"]), res_p)

            # 2. Shrunk collider missing 30 mm of +X visual extent
            miss_dir = Path(td) / "miss/00000"
            miss_dir.mkdir(parents=True)
            small_hull = centered["model"].points.copy()
            small_hull[small_hull[:, 0] > 0, 0] -= 0.030
            s2u.write_rigid_usdz(miss_dir / "object.usdz", centered, [small_hull])
            (miss_dir / "metadata.json").write_text(json.dumps(meta))
            (miss_dir / "description.json").write_text(json.dumps(desc))
            res_m = s2u.validate_rigid_asset(miss_dir)
            self.assertFalse(res_m["ok"])
            self.assertTrue(any("misses visual bbox" in e for e in res_m["errors"]), res_m)

    def test_part_hulls_prunes_enclosed_inlays_and_micro_emblems_but_keeps_structural_protrusions(self):
        def _box_part(name: str, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> s2u.PartMesh:
            x0, y0, z0 = lo
            x1, y1, z1 = hi
            pts = np.array(
                [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
                dtype=np.float64,
            )
            tris = np.array(
                [
                    [0, 1, 3],
                    [0, 3, 2],
                    [4, 6, 7],
                    [4, 7, 5],
                    [0, 4, 5],
                    [0, 5, 1],
                    [2, 3, 7],
                    [2, 7, 6],
                    [0, 2, 6],
                    [0, 6, 4],
                    [1, 5, 7],
                    [1, 7, 3],
                ],
                dtype=np.int64,
            )
            return s2u.PartMesh(
                name=name, points=pts, triangles=tris, normals=None, uv=None, material=s2u.MaterialSpec(name)
            )

        parts = {
            "model": _box_part("model", (-0.03, -0.03, -0.025), (0.03, 0.03, 0.025)),
            # Structural side drawer sticking out +35 mm -> MUST be kept
            "drawer": _box_part("drawer", (0.025, -0.015, 0.000), (0.065, 0.015, 0.012)),
            # Recessed internal tongue completely inside model -> MUST be pruned
            "usbc_tongue": _box_part("usbc_tongue", (-0.003, 0.026, -0.020), (0.003, 0.029, -0.019)),
            # Tiny 0.005 cm^3 decorative emblem sitting 0.2 mm proud on top of model -> MUST be pruned
            "emblem": _box_part("emblem", (-0.002, -0.002, 0.025), (0.002, 0.002, 0.0253)),
        }
        hulls, mode, stats = s2u.build_collision_hulls(parts, mode="part_hulls")
        self.assertEqual(mode, "part_hulls")
        self.assertEqual(len(hulls), 2)
        self.assertEqual(set(stats.get("pruned_parts", [])), {"usbc_tongue", "emblem"})


@unittest.skipUnless(HAS_SCULTA, "sculta / npx sculta-3d CLI not available")
class ScultaEndToEndTests(unittest.TestCase):
    def test_basket_00000_end_to_end_and_object_names(self):
        with tempfile.TemporaryDirectory() as td:
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                BASKET_RECIPE,
                ovl / "Rigid",
                category="basket",
                index=0,
                spec_path=BASKET_SPEC,
                collision_mode="auto",
                fail_on_critique=True,
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "hollow_rect")
            self.assertEqual(summary["sculta"]["sculta_findings"], [])
            self.assertGreater(summary["sculta"]["hull_stats"]["cavity_probes_checked"], 500)
            self.assertLessEqual(summary["validation"]["max_collider_verts"], 64)
            self.assertEqual(summary["validation"]["measurements_mm"], {"长": 358.0, "宽": 253.0, "高": 96.0})
            self.assertEqual(
                set(summary["validation"]["visual_parts"]),
                {"/root/visual/model", "/root/visual/grip_pos", "/root/visual/grip_neg"},
            )
            self.assertGreater(summary["validation"]["stability_margin_mm"], 50.0)

            # Verify full assembled oriented_bbox.extents and physics.size match measured spec.json
            basket_spec = json.loads(BASKET_SPEC.read_text(encoding="utf-8"))
            spec_dims = s2u.parse_spec_dimensions_mm(basket_spec["dimensions_mm"])
            meta = json.loads((asset_dir / "metadata.json").read_text(encoding="utf-8"))
            obb_ext_m = np.asarray(meta["geometry"]["oriented_bbox"]["extents"], dtype=np.float64)
            expected_m = np.array([spec_dims["长"], spec_dims["宽"], spec_dims["高"]], dtype=np.float64) / 1000.0
            np.testing.assert_allclose(obb_ext_m, expected_m, atol=5e-4)
            np.testing.assert_allclose(np.asarray(meta["physics"]["size"], dtype=np.float64), expected_m, atol=5e-4)
            obb_mm = {
                "长": float(obb_ext_m[0] * 1000.0),
                "宽": float(obb_ext_m[1] * 1000.0),
                "高": float(obb_ext_m[2] * 1000.0),
            }
            self.assertEqual(s2u.check_measurements_tolerance(obb_mm, spec_dims), [])

            # Verify grips are seated flush at the top rim (visible from top & inside) within L = 358 mm,
            # and verify collider 3D bbox matches visual 3D bbox tightly (no off-center phantom collider).
            st = Usd.Stage.Open(str(asset_dir / "object.usdz"))
            vis_pts = []
            col_pts = []
            for p in st.Traverse():
                if not p.IsA(UsdGeom.Mesh):
                    continue
                pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                pstr = str(p.GetPath())
                if pstr.startswith("/root/visual/"):
                    vis_pts.append(pts)
                    if pstr in ("/root/visual/grip_pos", "/root/visual/grip_neg"):
                        self.assertAlmostEqual(float(pts[:, 2].max()), 0.048, places=4)
                        self.assertLessEqual(float(np.max(np.abs(pts[:, 0]))), 0.17901)
                elif pstr.startswith("/root/collision/"):
                    col_pts.append(pts)
            all_vis = np.vstack(vis_pts)
            all_col = np.vstack(col_pts)
            np.testing.assert_allclose(all_col.min(axis=0), all_vis.min(axis=0), atol=1e-3)
            np.testing.assert_allclose(all_col.max(axis=0), all_vis.max(axis=0), atol=1e-3)

            # Apply canonical instruction names and re-validate -> 0 errors, 0 warnings
            table = object_names.load()
            applied = object_names.apply(ovl, table)
            self.assertEqual(applied, ["Rigid/basket/00000"])
            self.assertEqual(object_names.missing(ovl, table), [])
            res = s2u.validate_rigid_asset(asset_dir, spec_path=BASKET_SPEC)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["warnings"], [])

    def test_ceramic_cup_00000_end_to_end_with_rt_color_and_cavity(self):
        with tempfile.TemporaryDirectory() as td:
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                CUP_RECIPE,
                ovl / "Rigid",
                category="ceramic_cup",
                index=0,
                spec_path=CUP_SPEC,
                collision_mode="auto",
                fail_on_critique=True,
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "hollow_polar")
            self.assertGreater(summary["sculta"]["hull_stats"]["cavity_probes_checked"], 500)
            self.assertEqual(summary["meta"]["visual"], {"color_parts": ["model"]})
            self.assertEqual(summary["validation"]["measurements_mm"], {"杯口外径": 73.1, "杯底": 58.4, "杯高": 92.0})
            cup_spec = json.loads(CUP_SPEC.read_text(encoding="utf-8"))
            cup_spec_dims = s2u.parse_spec_dimensions_mm(cup_spec["dimensions_mm"])
            cup_meta = json.loads((asset_dir / "metadata.json").read_text(encoding="utf-8"))
            cup_obb_m = np.asarray(cup_meta["geometry"]["oriented_bbox"]["extents"], dtype=np.float64)
            cup_expected_m = (
                np.array(
                    [cup_spec_dims["杯口外径"], cup_spec_dims["杯口外径"], cup_spec_dims["杯高"]],
                    dtype=np.float64,
                )
                / 1000.0
            )
            np.testing.assert_allclose(cup_obb_m, cup_expected_m, atol=5e-4)
            # Verify round-trip USD collision APIs
            st = Usd.Stage.Open(str(asset_dir / "object.usdz"))
            hulls = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
            self.assertGreaterEqual(len(hulls), 17)

    def test_fail_on_critique_blocks_intersecting_parts(self):
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "overlap.sculta"
            sc.write_text(
                'units("mm")\na = box(40, 40, 40) | align_z0(0)\nb = box(40, 40, 40) | move(10, 0, 0) | align_z0(0)\n'
            )
            with self.assertRaises(s2u.ScultaCritiqueError):
                s2u.build_asset_from_sculta(
                    sc,
                    Path(td) / "Rigid",
                    category="bad_box",
                    index=0,
                    fail_on_critique=True,
                )

    def test_invalid_sculta_syntax_raises_sculta_error(self):
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "broken.sculta"
            sc.write_text("this is not valid sculta syntax @@@\n")
            with self.assertRaises(s2u.ScultaError):
                s2u.run_sculta(sc, Path(td) / "out.glb")

    def test_plain_brep_cylinder_cup_with_no_midheight_vertices_stays_hollow(self):
        """A B-rep cylinder cup has vertices ONLY at z=0, z=tb, z=H (zero mid-height vertices).
        Colliders MUST NOT collapse to r_in=0 and block the cavity!"""
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "plain_cup.sculta"
            sc.write_text(
                'units("mm")\n'
                "_outer = cyl(36.0, 92.0, segs=32) | align_z0(0.0)\n"
                "_inner = cyl(32.0, 90.0, segs=32) | align_z0(7.0)\n"
                'model = _outer | cut(_inner) | mat("Cup", color=(0.8, 0.8, 0.8), roughness=0.3)\n'
            )
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                sc, ovl / "Rigid", category="plain_cup", index=0, collision_mode="auto", fail_on_critique=True
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "hollow_polar")
            self.assertGreater(summary["sculta"]["hull_stats"]["cavity_probes_checked"], 500)
            # Explicitly verify the center of the cavity (x=0, y=0, z=0.0) is NOT inside ANY collision hull!
            st = Usd.Stage.Open(str(asset_dir / "object.usdz"))
            hulls = [
                np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                for p in st.Traverse()
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            from scipy.spatial import ConvexHull

            mid_cavity_probes = np.array([[0.0, 0.0, z] for z in np.linspace(-0.030, 0.040, 15)])
            for i, h in enumerate(hulls):
                eq = ConvexHull(h).equations
                inside = (mid_cavity_probes @ eq[:, :3].T + eq[:, 3]).max(axis=1) < -1e-5
                self.assertFalse(np.any(inside), f"hull_{i:02d} blocked plain B-rep cup cavity!")

    def test_asymmetric_mug_with_fused_handle_preserves_cavity_and_body_radius(self):
        """A mug whose handle is unioned into the single `model` mesh shifts bbox X center off the cavity axis.
        Auto mode must still classify hollow_polar, keep the cavity centered on the body, and not inflate body walls."""
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "mug.sculta"
            sc.write_text(
                'units("mm")\n'
                "_body = cyl(42.0, 100.0, segs=32) | align_z0(0.0)\n"
                "_cav = cyl(38.0, 100.0, segs=32) | align_z0(6.0)\n"
                "_h_outer = box(36.0, 12.0, 62.0) | move(56.0, 0.0, 52.0)\n"
                "_h_hole = box(26.0, 20.0, 44.0) | move(55.0, 0.0, 52.0)\n"
                "_handle = _h_outer | cut(_h_hole)\n"
                'model = _body | add(_handle) | cut(_cav) | mat("Mug", color=(0.9, 0.9, 0.85), roughness=0.4)\n'
            )
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                sc, ovl / "Rigid", category="mug_fused", index=0, collision_mode="auto", fail_on_critique=True
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "hollow_polar")
            st = Usd.Stage.Open(str(asset_dir / "object.usdz"))
            hulls = [
                np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                for p in st.Traverse()
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            # Body center in centered coords: original X in [-42, +74] -> shift_x = -16 mm -> body axis at x = -0.016 m!
            from scipy.spatial import ConvexHull

            axis_probes = np.array([[-0.016, 0.0, z] for z in np.linspace(-0.035, 0.045, 15)])
            for i, h in enumerate(hulls):
                eq = ConvexHull(h).equations
                inside = (axis_probes @ eq[:, :3].T + eq[:, 3]).max(axis=1) < -1e-5
                self.assertFalse(np.any(inside), f"hull_{i:02d} intrudes into fused-handle mug cavity!")
            # Body wall on -X side must NOT be inflated by the handle (+32 mm): max |y| of all hulls <= 46 mm,
            # AND the fused handle on +X (+58 mm) must be covered by collision hulls.
            all_col = np.vstack(hulls)
            self.assertLessEqual(float(np.max(np.abs(all_col[:, 1]))), 0.048)
            self.assertGreaterEqual(float(all_col[:, 0].max()), 0.055)

    def test_open_bottom_ring_annulus_has_no_floor_plate_blocking_through_hole(self):
        """A through-hole ring (like nano_glue tape roll) has NO floor and must stay open bottom-to-top."""
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "ring.sculta"
            sc.write_text(
                'units("mm")\n'
                "_o = cyl(36.25, 29.85, segs=32) | align_z0(0.0)\n"
                "_i = cyl(19.385, 34.0, segs=32) | align_z0(-2.0)\n"
                'model = _o | cut(_i) | mat("Tape", color=(0.95, 0.96, 0.98), roughness=0.1)\n'
            )
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                sc, ovl / "Rigid", category="ring_tape", index=0, collision_mode="auto", fail_on_critique=True
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "hollow_polar")
            st = Usd.Stage.Open(str(asset_dir / "object.usdz"))
            hulls = [
                np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                for p in st.Traverse()
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            from scipy.spatial import ConvexHull

            # Center axis from very bottom to top MUST be open!
            through_probes = np.array([[0.0, 0.0, z] for z in np.linspace(-0.013, 0.013, 11)])
            for i, h in enumerate(hulls):
                eq = ConvexHull(h).equations
                inside = (through_probes @ eq[:, :3].T + eq[:, 3]).max(axis=1) < -1e-5
                self.assertFalse(np.any(inside), f"hull_{i:02d} sealed open-bottom ring through-hole!")

    def test_tapered_revolve_cup_with_center_poles_and_zero_midheight_vertices(self):
        """A smooth tapered revolved cup has vertices ONLY at z=0, z=7, z=92 AND center poles at r=0.
        Exact mesh slicing must keep mid-height staves hollow without falling back to r=0."""
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "tapered.sculta"
            sc.write_text(
                'units("mm")\n'
                "model = revolve([\n"
                "  (0.0, 0.0), (26.0, 0.0), (38.0, 92.0), (34.0, 92.0), (22.0, 7.0), (0.0, 7.0)\n"
                '], segs=36) | mat("Cup", color=(0.8, 0.8, 0.8), roughness=0.3)\n'
            )
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                sc, ovl / "Rigid", category="tapered_cup", index=0, collision_mode="auto", fail_on_critique=True
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "hollow_polar")
            self.assertGreater(summary["sculta"]["hull_stats"]["cavity_probes_checked"], 500)
            st = Usd.Stage.Open(str(asset_dir / "object.usdz"))
            hulls = [
                np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                for p in st.Traverse()
                if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            from scipy.spatial import ConvexHull

            mid_probes = np.array([[0.0, 0.0, z] for z in np.linspace(-0.035, 0.044, 15)])
            for i, h in enumerate(hulls):
                eq = ConvexHull(h).equations
                inside = (mid_probes @ eq[:, :3].T + eq[:, 3]).max(axis=1) < -1e-5
                self.assertFalse(np.any(inside), f"hull_{i:02d} blocked tapered cup cavity!")

    def test_solid_housing_with_localized_scroll_well_not_misclassified_as_hollow(self):
        """A solid electronics housing (e.g. wireless mouse) with a localized recessed pocket (scroll-wheel well)
        must NOT be misclassified as a hollow cup/basket under auto mode, and supports per-part measure_map rules."""
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "mouse_like.sculta"
            sc.write_text(
                'units("mm")\n'
                "_body = box(60.0, 106.0, 36.0) | align_z0(0.0)\n"
                "_well = box(10.0, 22.0, 24.0) | move(0.0, 28.0, 26.0)\n"
                'model = _body | cut(_well) | mat("Body", color=(0.2, 0.2, 0.22), roughness=0.45)\n'
                "scroll_wheel = cyl(10.5, 6.8, segs=32, axis=x) | move(0.0, 28.0, 25.0) "
                '| mat("Wheel", color=(0.1, 0.1, 0.12), roughness=0.65)\n'
            )
            ovl = Path(td) / "ovl"
            asset_dir, summary = s2u.build_asset_from_sculta(
                sc,
                ovl / "Rigid",
                category="mouse_test",
                index=0,
                collision_mode="auto",
                measure_map={
                    "length": "all_y",
                    "width": "all_x",
                    "wheel_w": "scroll_wheel_x",
                    "wheel_d": "scroll_wheel_y",
                },
                fail_on_critique=True,
            )
            self.assertEqual(summary["sculta"]["collision_mode"], "part_hulls")
            self.assertTrue(summary["validation"]["ok"])
            self.assertLessEqual(summary["validation"]["num_colliders"], 2)
            meas = summary["validation"]["measurements_mm"]
            self.assertAlmostEqual(meas["wheel_w"], 6.8, delta=0.1)
            self.assertAlmostEqual(meas["wheel_d"], 21.0, delta=0.2)

    def test_solid_housings_with_grooves_adjacent_or_corner_pockets_and_domed_dimple_stay_solid(self):
        """Regression guard for _analyze_hollow_mesh(): surrounding grooves, adjacent pockets,
        off-center corner pockets, and single-slice domed-top dimples must NOT fool auto-mode into
        hollow_rect/hollow_polar, while thick-walled vessels and shallow dishes stay hollow."""
        cases = [
            (
                "well_plus_groove",
                'units("mm")\n'
                "_body = box(62.0, 107.0, 38.0) | align_z0(0.0)\n"
                "_well = box(10.0, 22.0, 24.0) | move(0.0, 28.0, 26.0)\n"
                "_groove = (box(16.0, 34.0, 14.0) | move(0.0, 22.0, 31.0)) "
                "| cut(box(14.5, 32.5, 16.0) | move(0.0, 22.0, 31.0))\n"
                'model = _body | cut(_well) | cut(_groove) | mat("B", color=(0.2, 0.2, 0.2))\n',
                "solid",
            ),
            (
                "adjacent_pockets",
                'units("mm")\n'
                "_body = box(62.0, 107.0, 38.0) | align_z0(0.0)\n"
                "_w1 = box(12.0, 22.0, 24.0) | move(0.0, 26.0, 26.0)\n"
                "_w2 = box(12.0, 14.0, 24.0) | move(0.0, 5.0, 26.0)\n"
                "_w3 = box(12.0, 22.0, 24.0) | move(15.0, 26.0, 26.0)\n"
                "_w4 = box(12.0, 22.0, 24.0) | move(-15.0, 26.0, 26.0)\n"
                'model = _body | cut(_w1) | cut(_w2) | cut(_w3) | cut(_w4) | mat("B", color=(0.2, 0.2, 0.2))\n',
                "solid",
            ),
            (
                "corner_pocket",
                'units("mm")\n'
                "_body = box(60.0, 100.0, 36.0) | align_z0(0.0)\n"
                "_well = box(14.0, 20.0, 24.0) | move(20.0, 36.0, 24.0)\n"
                'model = _body | cut(_well) | mat("B", color=(0.2, 0.2, 0.2))\n',
                "solid",
            ),
            (
                "domed_top_dimple",
                'units("mm")\n'
                "_dome = revolve([(0.0, 0.0), (32.0, 0.0), (30.0, 20.0), "
                "(22.0, 28.0), (14.0, 36.0), (0.0, 38.0)], segs=36)\n"
                "_pocket = cyl(11.0, 12.0, segs=24) | move(0.0, 0.0, 33.0)\n"
                'model = _dome | cut(_pocket) | mat("B", color=(0.2, 0.2, 0.2))\n',
                "solid",
            ),
            (
                "thick_mortar",
                'units("mm")\n'
                "_o = cyl(40.0, 80.0, segs=32) | align_z0(0.0)\n"
                "_i = cyl(17.0, 72.0, segs=32) | align_z0(10.0)\n"
                'model = _o | cut(_i) | mat("M", color=(0.6, 0.6, 0.6))\n',
                "hollow_polar",
            ),
            (
                "shallow_dish",
                'units("mm")\n'
                "_o = cyl(60.0, 24.0, segs=32) | align_z0(0.0)\n"
                "_i = cyl(54.0, 14.0, segs=32) | align_z0(12.0)\n"
                'model = _o | cut(_i) | mat("D", color=(0.9, 0.9, 0.9))\n',
                "hollow_polar",
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, recipe, expected_mode in cases:
                with self.subTest(case=name):
                    sc = Path(td) / f"{name}.sculta"
                    sc.write_text(recipe)
                    _, summary = s2u.build_asset_from_sculta(
                        sc,
                        Path(td) / f"ovl_{name}" / "Rigid",
                        category=name,
                        index=0,
                        collision_mode="auto",
                        fail_on_critique=True,
                    )
                    self.assertEqual(summary["sculta"]["collision_mode"], expected_mode)
                    self.assertTrue(summary["validation"]["ok"], summary["validation"])


class GlbDirectAndTextureTests(unittest.TestCase):
    def _write_textured_glb(self, out_glb: Path) -> None:
        import io
        import struct

        from PIL import Image

        # Unit cube in Y-up glTF space with UVs and an embedded PNG baseColorTexture.
        pts = np.array(
            [
                [-0.5, 0.0, -0.5],
                [0.5, 0.0, -0.5],
                [0.5, 0.0, 0.5],
                [-0.5, 0.0, 0.5],
                [-0.5, 1.0, -0.5],
                [0.5, 1.0, -0.5],
                [0.5, 1.0, 0.5],
                [-0.5, 1.0, 0.5],
            ],
            dtype=np.float32,
        )
        uvs = np.array(
            [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 1]],
            dtype=np.float32,
        )
        idx = np.array(
            [
                0,
                2,
                1,
                0,
                3,
                2,
                4,
                5,
                6,
                4,
                6,
                7,
                0,
                1,
                5,
                0,
                5,
                4,
                2,
                3,
                7,
                2,
                7,
                6,
                1,
                2,
                6,
                1,
                6,
                5,
                3,
                0,
                4,
                3,
                4,
                7,
            ],
            dtype=np.uint16,
        )
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (220, 40, 30)).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        def pad4(b: bytes) -> bytes:
            rem = len(b) % 4
            return b + (b"\x00" * (4 - rem) if rem else b"")

        b_pts = pad4(pts.tobytes())
        b_uv = pad4(uvs.tobytes())
        b_idx = pad4(idx.tobytes())
        b_png = pad4(png_bytes)
        off_uv = len(b_pts)
        off_idx = off_uv + len(b_uv)
        off_png = off_idx + len(b_idx)
        bin_blob = b_pts + b_uv + b_idx + b_png

        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "model", "mesh": 0}],
            "meshes": [
                {
                    "name": "model",
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                            "indices": 2,
                            "material": 0,
                        }
                    ],
                }
            ],
            "materials": [
                {
                    "name": "PaintedLogo",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0},
                        "roughnessFactor": 0.35,
                        "metallicFactor": 0.1,
                    },
                }
            ],
            "textures": [{"source": 0}],
            "images": [{"bufferView": 3, "mimeType": "image/png"}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pts.tobytes())},
                {"buffer": 0, "byteOffset": off_uv, "byteLength": len(uvs.tobytes())},
                {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx.tobytes())},
                {"buffer": 0, "byteOffset": off_png, "byteLength": len(png_bytes)},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(pts), "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": len(uvs), "type": "VEC2"},
                {"bufferView": 2, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
            ],
            "buffers": [{"byteLength": len(bin_blob)}],
        }
        jbytes = json.dumps(doc).encode("utf-8")
        if len(jbytes) % 4:
            jbytes += b" " * (4 - len(jbytes) % 4)
        total = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
        out_glb.write_bytes(
            struct.pack("<III", s2u.GLB_MAGIC, 2, total)
            + struct.pack("<II", len(jbytes), s2u.GLB_CHUNK_JSON)
            + jbytes
            + struct.pack("<II", len(bin_blob), s2u.GLB_CHUNK_BIN)
            + bin_blob
        )

    def test_from_glb_embeds_base_color_texture_and_target_size(self):
        import zipfile

        from pxr import Usd, UsdShade

        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "sample.glb"
            self._write_textured_glb(glb)
            out_root = Path(td) / "ovl" / "Rigid"
            rc = s2u.main(
                [
                    str(glb),
                    "--from-glb",
                    "--out-root",
                    str(out_root),
                    "--category",
                    "textured_box",
                    "--index",
                    "3",
                    "--target-size-mm",
                    "120,80,200",
                    "--yaw-deg",
                    "90",
                    "--mass-kg",
                    "0.35",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            asset_dir = out_root / "textured_box" / "00003"
            usdz = asset_dir / "object.usdz"
            self.assertTrue(usdz.is_file())

            with zipfile.ZipFile(usdz) as zf:
                names = set(zf.namelist())
                self.assertIn("object.usdc", names)
                self.assertIn("textures/PaintedLogo.png", names)

            st = Usd.Stage.Open(str(usdz))
            mdl_sh = UsdShade.Shader(st.GetPrimAtPath("/root/_materials/PaintedLogo/Shader"))
            self.assertEqual(str(mdl_sh.GetInput("diffuse_texture").Get().path), "./textures/PaintedLogo.png")
            uv_tex = UsdShade.Shader(st.GetPrimAtPath("/root/_materials/PaintedLogo/DiffuseTexture"))
            self.assertEqual(str(uv_tex.GetInput("file").Get().path), "./textures/PaintedLogo.png")

            meta = json.loads((asset_dir / "metadata.json").read_text(encoding="utf-8"))
            size_m = meta["physics"]["size"]
            self.assertAlmostEqual(size_m[0], 0.12, delta=0.001)
            self.assertAlmostEqual(size_m[1], 0.08, delta=0.001)
            self.assertAlmostEqual(size_m[2], 0.20, delta=0.001)

    def test_from_glb_uniform_scalar_target_size_and_invalid_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "sample.glb"
            self._write_textured_glb(glb)
            out_root = Path(td) / "ovl" / "Rigid"
            asset_dir, summary = s2u.build_asset_from_glb(
                glb,
                out_root,
                category="scaled_cube",
                index=0,
                target_size_mm=150.0,
                mass_kg=0.25,
            )
            self.assertTrue(summary["validation"]["ok"])
            self.assertAlmostEqual(max(summary["validation"]["size_m"]), 0.15, delta=0.001)
            with self.assertRaises(ValueError):
                s2u.build_asset_from_glb(glb, out_root, category="bad", index=0, target_size_mm=(-10.0, 20.0, 30.0))

    def test_from_glb_allow_open_mesh_passes_post_write_validation(self):
        import struct

        box_pts = np.array(
            [
                [-0.05, 0.0, -0.05],
                [0.05, 0.0, -0.05],
                [0.05, 0.0, 0.05],
                [-0.05, 0.0, 0.05],
                [-0.05, 0.1, -0.05],
                [0.05, 0.1, -0.05],
                [0.05, 0.1, 0.05],
                [-0.05, 0.1, 0.05],
            ],
            dtype=np.float32,
        )
        box_idx = np.array(
            [
                0,
                2,
                1,
                0,
                3,
                2,
                4,
                5,
                6,
                4,
                6,
                7,
                0,
                1,
                5,
                0,
                5,
                4,
                1,
                2,
                6,
                1,
                6,
                5,
                2,
                3,
                7,
                2,
                7,
                6,
                3,
                0,
                4,
                3,
                4,
                7,
            ],
            dtype=np.uint16,
        )
        # Zero-volume planar decal quad on X=0
        quad_pts = np.array(
            [[0.0, 0.02, -0.04], [0.0, 0.02, 0.04], [0.0, 0.08, 0.04], [0.0, 0.08, -0.04]],
            dtype=np.float32,
        )
        quad_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

        def pad4(b: bytes) -> bytes:
            return b + b"\x00" * ((-len(b)) % 4)

        b0, b1, b2, b3 = map(pad4, (box_pts.tobytes(), box_idx.tobytes(), quad_pts.tobytes(), quad_idx.tobytes()))
        blob = b0 + b1 + b2 + b3
        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"name": "body", "mesh": 0}, {"name": "label_quad", "mesh": 1}],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]},
                {"primitives": [{"attributes": {"POSITION": 2}, "indices": 3}]},
            ],
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": box_pts.nbytes},
                {"buffer": 0, "byteOffset": len(b0), "byteLength": box_idx.nbytes},
                {"buffer": 0, "byteOffset": len(b0) + len(b1), "byteLength": quad_pts.nbytes},
                {"buffer": 0, "byteOffset": len(b0) + len(b1) + len(b2), "byteLength": quad_idx.nbytes},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(box_pts), "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": len(box_idx), "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": len(quad_pts), "type": "VEC3"},
                {"bufferView": 3, "componentType": 5123, "count": len(quad_idx), "type": "SCALAR"},
            ],
        }
        jbytes = json.dumps(doc).encode("utf-8")
        jbytes += b" " * ((-len(jbytes)) % 4)
        glb_bytes = (
            struct.pack("<III", s2u.GLB_MAGIC, 2, 12 + 8 + len(jbytes) + 8 + len(blob))
            + struct.pack("<II", len(jbytes), s2u.GLB_CHUNK_JSON)
            + jbytes
            + struct.pack("<II", len(blob), s2u.GLB_CHUNK_BIN)
            + blob
        )
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "with_quad.glb"
            gp.write_bytes(glb_bytes)
            adir, summary = s2u.build_asset_from_glb(
                gp, Path(td) / "out", category="open_decal", collision_mode="solid", allow_open_mesh=True
            )
            self.assertTrue(summary["validation"]["ok"], summary["validation"])
            self.assertEqual(s2u.main([str(adir), "--validate-only", "--allow-open-mesh"]), 0)
            self.assertEqual(s2u.main([str(adir), "--validate-only"]), 1)

    def test_from_glb_duplicate_material_names_preserved_distinctly(self):
        import struct

        from pxr import Usd, UsdShade

        pts = np.array(
            [
                [-0.05, 0.0, -0.05],
                [0.05, 0.0, -0.05],
                [0.05, 0.0, 0.05],
                [-0.05, 0.0, 0.05],
                [-0.05, 0.1, -0.05],
                [0.05, 0.1, -0.05],
                [0.05, 0.1, 0.05],
                [-0.05, 0.1, 0.05],
            ],
            dtype=np.float32,
        )
        idx = np.array(
            [
                0,
                2,
                1,
                0,
                3,
                2,
                4,
                5,
                6,
                4,
                6,
                7,
                0,
                1,
                5,
                0,
                5,
                4,
                1,
                2,
                6,
                1,
                6,
                5,
                2,
                3,
                7,
                2,
                7,
                6,
                3,
                0,
                4,
                3,
                4,
                7,
            ],
            dtype=np.uint16,
        )
        b0 = pts.tobytes() + b"\x00" * ((-pts.nbytes) % 4)
        b1 = idx.tobytes() + b"\x00" * ((-idx.nbytes) % 4)
        blob = b0 + b1
        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [
                {"name": "part_red", "mesh": 0, "translation": [0.0, 0.0, 0.0]},
                {"name": "part_blue", "mesh": 1, "translation": [0.0, 0.1, 0.0]},
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
                {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 1}]},
            ],
            "materials": [
                {"name": "Material", "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.1, 0.1, 1.0]}},
                {"name": "Material", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.9, 1.0]}},
            ],
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": pts.nbytes},
                {"buffer": 0, "byteOffset": len(b0), "byteLength": idx.nbytes},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(pts), "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
            ],
        }
        jbytes = json.dumps(doc).encode("utf-8")
        jbytes += b" " * ((-len(jbytes)) % 4)
        glb_bytes = (
            struct.pack("<III", s2u.GLB_MAGIC, 2, 12 + 8 + len(jbytes) + 8 + len(blob))
            + struct.pack("<II", len(jbytes), s2u.GLB_CHUNK_JSON)
            + jbytes
            + struct.pack("<II", len(blob), s2u.GLB_CHUNK_BIN)
            + blob
        )
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "dup_mats.glb"
            gp.write_bytes(glb_bytes)
            adir, summary = s2u.build_asset_from_glb(gp, Path(td) / "out", category="dup_mats", collision_mode="solid")
            self.assertTrue(summary["validation"]["ok"])
            st = Usd.Stage.Open(str(adir / "object.usdz"))
            mat_names = sorted(c.GetName() for c in st.GetPrimAtPath("/root/_materials").GetChildren())
            self.assertEqual(len(mat_names), 2, mat_names)
            m0 = UsdShade.MaterialBindingAPI(st.GetPrimAtPath("/root/visual/model")).ComputeBoundMaterial()[0]
            m1 = UsdShade.MaterialBindingAPI(st.GetPrimAtPath("/root/visual/part_blue")).ComputeBoundMaterial()[0]
            self.assertNotEqual(str(m0.GetPath()), str(m1.GetPath()))
            c0 = UsdShade.Shader(st.GetPrimAtPath(f"{m0.GetPath()}/Shader")).GetInput("diffuse_color_constant").Get()
            c1 = UsdShade.Shader(st.GetPrimAtPath(f"{m1.GetPath()}/Shader")).GetInput("diffuse_color_constant").Get()
            self.assertGreater(c0[0], 0.8)
            self.assertGreater(c1[2], 0.8)


if __name__ == "__main__":
    unittest.main()
