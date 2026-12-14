"""CPU tests for scripts/scenes/ply_tomography.py and scripts/scenes/bvh_audit.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.scenes import bvh_audit, ply_tomography

ROOT = Path(__file__).resolve().parents[2]
OFFICE_SCENE = ROOT / "real2sim/scenes/real_scene1_office"


def _write_synthetic_3dgs_ply(
    path: Path,
    xyz: np.ndarray,
    *,
    rgb: np.ndarray | None = None,
    opacity_logit: np.ndarray | None = None,
    log_scale: np.ndarray | None = None,
    fmt: str = "binary_little_endian",
) -> Path:
    n = len(xyz)
    if rgb is None:
        rgb = np.full((n, 3), 0.7, dtype=np.float32)
    f_dc = (rgb - 0.5) / ply_tomography.SH_C0
    if opacity_logit is None:
        opacity_logit = np.full(n, 3.0, dtype=np.float32)  # sigmoid ~ 0.95
    if log_scale is None:
        log_scale = np.full((n, 3), np.log(0.02), dtype=np.float32)

    header = (
        "ply\n"
        f"format {fmt} 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "end_header\n"
    ).encode("ascii")

    if fmt == "ascii":
        rows = [
            f"{xyz[i, 0]:.6f} {xyz[i, 1]:.6f} {xyz[i, 2]:.6f} "
            f"{f_dc[i, 0]:.6f} {f_dc[i, 1]:.6f} {f_dc[i, 2]:.6f} "
            f"{opacity_logit[i]:.6f} {log_scale[i, 0]:.6f} {log_scale[i, 1]:.6f} {log_scale[i, 2]:.6f}\n"
            for i in range(n)
        ]
        path.write_bytes(header + "".join(rows).encode("ascii"))
        return path

    endian = "<" if fmt == "binary_little_endian" else ">"
    dt = np.dtype(
        [
            (k, endian + "f4")
            for k in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2")
        ]
    )
    arr = np.zeros(n, dtype=dt)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["f_dc_0"] = f_dc[:, 0]
    arr["f_dc_1"] = f_dc[:, 1]
    arr["f_dc_2"] = f_dc[:, 2]
    arr["opacity"] = opacity_logit
    arr["scale_0"] = log_scale[:, 0]
    arr["scale_1"] = log_scale[:, 1]
    arr["scale_2"] = log_scale[:, 2]
    path.write_bytes(header + arr.tobytes())
    return path


def _add_usd_box(
    stage: Usd.Stage,
    path: str,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    *,
    collider: bool = False,
    translate: tuple[float, float, float] | None = None,
) -> UsdGeom.Mesh:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    pts = [
        Gf.Vec3f(x0, y0, z0),
        Gf.Vec3f(x1, y0, z0),
        Gf.Vec3f(x1, y1, z0),
        Gf.Vec3f(x0, y1, z0),
        Gf.Vec3f(x0, y0, z1),
        Gf.Vec3f(x1, y0, z1),
        Gf.Vec3f(x1, y1, z1),
        Gf.Vec3f(x0, y1, z1),
    ]
    tris = [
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
    ]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr([3] * 12)
    m.CreateFaceVertexIndicesAttr(tris)
    if translate is not None:
        m.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if collider:
        m.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return m


class PlyTomographyTests(unittest.TestCase):
    def test_memmap_streaming_info_and_multilevel_slices(self):
        rng = np.random.default_rng(7)
        # Floor at z=0.0, tabletop at z=0.75 (x in [-0.7, 0.7], y in [-0.35, 0.35]), 2F slab at z=4.40,
        # plus low-opacity floaters and giant-scale floaters that must be filtered out!
        floor_pts = np.column_stack([rng.uniform(-4, 4, 600), rng.uniform(-3, 3, 600), rng.normal(0.0, 0.01, 600)])
        table_pts = np.column_stack(
            [rng.uniform(-0.7, 0.7, 500), rng.uniform(-0.35, 0.35, 500), rng.normal(0.75, 0.005, 500)]
        )
        mezz_pts = np.column_stack([rng.uniform(-4, 4, 600), rng.uniform(0, 3, 600), rng.normal(4.40, 0.01, 600)])
        ghost_pts = np.column_stack([rng.uniform(-10, 10, 200), rng.uniform(-10, 10, 200), rng.uniform(1.5, 3.0, 200)])
        giant_pts = np.column_stack([rng.uniform(-10, 10, 100), rng.uniform(-10, 10, 100), rng.uniform(2.0, 2.5, 100)])
        nan_pts = np.array([[np.nan, 0.0, 0.0], [0.0, np.inf, 0.0]])

        xyz = np.vstack([floor_pts, table_pts, mezz_pts, ghost_pts, giant_pts, nan_pts])
        op = np.concatenate(
            [
                np.full(len(floor_pts) + len(table_pts) + len(mezz_pts), 4.0),
                np.full(len(ghost_pts), -8.0),  # sigmoid ~ 0.0003 -> filtered out
                np.full(len(giant_pts) + len(nan_pts), 4.0),
            ]
        )
        log_scale = np.full((len(xyz), 3), np.log(0.02))
        log_scale[len(floor_pts) + len(table_pts) + len(mezz_pts) + len(ghost_pts) : -len(nan_pts)] = np.log(
            2.5
        )  # giant

        with tempfile.TemporaryDirectory() as td:
            ply = _write_synthetic_3dgs_ply(Path(td) / "scene.ply", xyz, opacity_logit=op, log_scale=log_scale)

            # Test info with small chunk_size to force multi-chunk memmap iteration
            info = ply_tomography.inspect_ply(ply, chunk_size=137, min_opacity=0.05, max_scale=0.5)
            self.assertEqual(info["total_vertices"], len(xyz))
            self.assertEqual(info["filtered_vertices"], len(floor_pts) + len(table_pts) + len(mezz_pts))
            peak_zs = [p["z_m"] for p in info["z_elevation_peaks"]]
            self.assertTrue(any(abs(z - 0.0) < 0.08 for z in peak_zs), peak_zs)
            self.assertTrue(any(abs(z - 0.75) < 0.08 for z in peak_zs), peak_zs)
            self.assertTrue(any(abs(z - 4.40) < 0.08 for z in peak_zs), peak_zs)

            # Single-pass multi-level slicing (including an empty slab at z=2.5!)
            out_dir = Path(td) / "slices"
            res = ply_tomography.render_tomography_slices(
                ply,
                axis="z",
                levels=[0.0, 0.75, 2.5, 4.4],
                thickness=0.12,
                resolution=0.05,
                out_path=out_dir,
                min_opacity=0.05,
                max_scale=0.5,
                chunk_size=137,
            )
            self.assertEqual(len(res), 4)
            self.assertEqual(res[0]["point_count"], len(floor_pts))
            self.assertEqual(res[1]["point_count"], len(table_pts))
            self.assertEqual(res[2]["point_count"], 0)  # empty slab handled cleanly
            self.assertEqual(res[3]["point_count"], len(mezz_pts))
            for item in res:
                png = Path(item["image_path"])
                self.assertTrue(png.is_file())
                self.assertTrue(png.with_suffix(".json").is_file())
                im = Image.open(png)
                self.assertEqual(im.size, (item["image_width_px"], item["image_height_px"]))

            # Verify exact pixel<->world coordinate mapping on the tabletop slice
            # (table at x in [-0.7, 0.7], y in [-0.35, 0.35])
            t_meta = res[1]
            arr = np.asarray(Image.open(t_meta["image_path"]))
            wb = t_meta["world_bounds"]
            mpp = t_meta["meters_per_pixel"]
            cx_px = int((0.0 - wb["u_min"]) / mpp)
            cy_px = int((wb["v_max"] - 0.0) / mpp)
            # Inside table footprint should have bright pixels above background (24)
            patch = arr[max(0, cy_px - 3) : cy_px + 4, max(0, cx_px - 3) : cx_px + 4]
            self.assertGreater(int(patch.max()), 60)

    def test_big_endian_ascii_and_elevation_axes_with_transform(self):
        # Single dense cluster at (x=1.0, y=2.0, z=1.5) in Z-up
        xyz = np.array([[1.0, 2.0, 1.5], [1.02, 2.01, 1.51], [0.99, 1.98, 1.49]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            for fmt in ("binary_big_endian", "ascii"):
                ply = _write_synthetic_3dgs_ply(Path(td) / f"{fmt}.ply", xyz, fmt=fmt)
                res_y = ply_tomography.render_tomography_slices(
                    ply, axis="y", levels=[2.0], thickness=0.2, resolution=0.05, out_path=Path(td) / f"{fmt}_y.png"
                )
                self.assertEqual(res_y[0]["point_count"], 3)
                self.assertEqual((res_y[0]["u_axis"], res_y[0]["v_axis"]), ("x", "z"))

            # Test Y-up -> Z-up transform: (1, 1.5, -2)_Yup -> (1, 2, 1.5)_Zup
            xyz_yup = np.array([[1.0, 1.5, -2.0]], dtype=np.float32)
            ply_yup = _write_synthetic_3dgs_ply(Path(td) / "yup.ply", xyz_yup)
            tf = ply_tomography.load_transform_matrix(y_up_to_z_up=True)
            info = ply_tomography.inspect_ply(ply_yup, transform=tf)
            np.testing.assert_allclose(info["bounds_min_m"], [1.0, 2.0, 1.5], atol=1e-4)

    def test_malformed_ply_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "not_ply.ply"
            bad.write_text("hello world\n")
            with self.assertRaisesRegex(ValueError, "Not a PLY"):
                ply_tomography.parse_ply_header(bad)

            trunc = Path(td) / "trunc.ply"
            trunc.write_bytes(
                b"ply\nformat binary_little_endian 1.0\nelement vertex 100\n"
                b"property float x\nproperty float y\nproperty float z\nend_header\n\x00\x00"
            )
            with self.assertRaisesRegex(ValueError, "Truncated"):
                ply_tomography.parse_ply_header(trunc)

    def test_nan_opacity_or_color_does_not_blackout_slice_and_uint8_dark_chunk_not_white(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1) NaN opacity with min_opacity=0 and NaN f_dc must NOT poison the entire slice
            xyz = np.array(
                [[-1.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 1.0, 0.0]],
                dtype=np.float32,
            )
            op = np.array([3.0, 3.0, np.nan, 3.0, 3.0], dtype=np.float32)
            rgb = np.array(
                [[0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [np.nan, 0.8, 0.8], [0.8, 0.8, 0.8]],
                dtype=np.float32,
            )
            ply_nan = _write_synthetic_3dgs_ply(tdp / "nan_attr.ply", xyz, rgb=rgb, opacity_logit=op)
            out_png = tdp / "nan_slice.png"
            res = ply_tomography.render_tomography_slices(
                ply_nan, axis="z", levels=[0.0], thickness=0.2, resolution=0.05, out_path=out_png, min_opacity=0.0
            )
            arr = np.asarray(Image.open(out_png))
            # Valid bright points must still render bright (not blacked out by NaN percentile!)
            self.assertGreater(int(arr[22:].max()), 100, f"NaN poisoned slice image: {res}")

            # 2) uint8 dark chunk (values <= 1) must stay dark (~0.004), NOT turn pure white (1.0)!
            hdr = (
                "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
            dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "<u1"), ("green", "<u1"), ("blue", "<u1")])
            rec = np.zeros(2, dtype=dt)
            rec["x"] = [0.0, 0.5]
            rec["red"] = [1, 200]
            rec["green"] = [1, 200]
            rec["blue"] = [1, 200]
            ply_u8 = tdp / "u8.ply"
            ply_u8.write_bytes(hdr + rec.tobytes())
            h_u8 = ply_tomography.parse_ply_header(ply_u8)
            chunks = list(ply_tomography.iter_ply_chunks(h_u8, chunk_size=1, min_opacity=0.0))
            self.assertEqual(len(chunks), 2)
            # First chunk had uint8 (1,1,1) -> must be ~1/255, NOT 1.0!
            self.assertLess(float(chunks[0][1].max()), 0.02)

    def test_duplicate_rounded_levels_do_not_overwrite_and_ascii_pre_vertex_element_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ply_ascii = tdp / "pre_elem.ply"
            ply_ascii.write_text(
                "ply\nformat ascii 1.0\n"
                "element camera 1\nproperty float cx\n"
                "element vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
                "999.0\n"
                "1.0 2.0 0.101\n"
                "1.5 2.5 0.104\n"
            )
            info = ply_tomography.inspect_ply(ply_ascii)
            self.assertEqual(info["filtered_vertices"], 2)
            self.assertAlmostEqual(info["bounds_min_m"][0], 1.0, places=3)

            res = ply_tomography.render_tomography_slices(
                ply_ascii, axis="z", levels=[0.101, 0.104], thickness=0.002, resolution=0.05, out_path=tdp / "out"
            )
            self.assertNotEqual(res[0]["image_path"], res[1]["image_path"])


class BvhAuditTests(unittest.TestCase):
    def test_aabb_bvh_matches_brute_force_ground_truth(self):
        rng = np.random.default_rng(123)
        n = 120
        centers = rng.uniform(-5.0, 5.0, size=(n, 3))
        half = rng.uniform(0.1, 0.8, size=(n, 3))
        mins = centers - half
        maxs = centers + half

        root = bvh_audit.build_aabb_bvh(mins, maxs, leaf_size=4)
        got = set(bvh_audit.query_bvh_self_pairs(root, mins, maxs, min_overlap=0.01))

        expected = set()
        for i in range(n):
            for j in range(i + 1, n):
                ov = np.minimum(maxs[i], maxs[j]) - np.maximum(mins[i], mins[j])
                if np.all(ov >= 0.01):
                    expected.add((i, j))
        self.assertEqual(got, expected)

    def test_multilayer_usd_flush_penetration_warning_and_containment(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Layer 1: table.usda (tabletop from z=0.70 to z=0.75, x in [-1, 1], y in [-0.5, 0.5])
            st_tab = Usd.Stage.CreateNew(str(tdp / "table.usda"))
            UsdGeom.SetStageUpAxis(st_tab, UsdGeom.Tokens.z)
            UsdGeom.Xform.Define(st_tab, "/World/Table")
            _add_usd_box(st_tab, "/World/Table/Top", (-1.0, -0.5, 0.70), (1.0, 0.5, 0.75))
            _add_usd_box(st_tab, "/World/Table/Top_col", (-1.0, -0.5, 0.70), (1.0, 0.5, 0.75), collider=True)
            # Big solid cabinet from x in [2, 3], y in [0, 1], z in [0, 1]
            _add_usd_box(st_tab, "/World/Table/Cabinet", (2.0, 0.0, 0.0), (3.0, 1.0, 1.0))
            st_tab.Save()

            # Layer 2: props.usda
            st_prp = Usd.Stage.CreateNew(str(tdp / "props.usda"))
            UsdGeom.SetStageUpAxis(st_prp, UsdGeom.Tokens.z)
            UsdGeom.Xform.Define(st_prp, "/World/Props")
            # 1) Flush cup sitting cleanly on top of table at z=0.750 (MUST NOT trigger!)
            _add_usd_box(st_prp, "/World/Props/FlushCup", (-0.5, -0.1, 0.750), (-0.4, 0.0, 0.850))
            # 2) Shallow 10 mm overlap -> WARNING
            _add_usd_box(st_prp, "/World/Props/WarnCup", (-0.2, -0.1, 0.740), (-0.1, 0.0, 0.840))
            # 3) Deep 35 mm penetration -> CRITICAL (mesh_intersection)
            _add_usd_box(st_prp, "/World/Props/DeepCup", (0.2, -0.1, 0.715), (0.3, 0.0, 0.815))
            _add_usd_box(st_prp, "/World/Props/DeepCup_col", (0.2, -0.1, 0.715), (0.3, 0.0, 0.815), collider=True)
            # 4) Buried cube strictly inside Cabinet with ZERO intersecting faces -> CRITICAL (containment)
            _add_usd_box(st_prp, "/World/Props/BuriedCube", (2.3, 0.3, 0.3), (2.7, 0.7, 0.7))
            # 5) Same-layer overlap inside props.usda (ignored in cross-layer, caught in scope=all)
            _add_usd_box(st_prp, "/World/Props/IntraA", (-0.8, 0.2, 0.75), (-0.6, 0.4, 0.85))
            _add_usd_box(st_prp, "/World/Props/IntraB", (-0.7, 0.2, 0.75), (-0.5, 0.4, 0.85))
            st_prp.Save()

            # Composed scene.usda
            st_root = Usd.Stage.CreateNew(str(tdp / "scene.usda"))
            UsdGeom.SetStageUpAxis(st_root, UsdGeom.Tokens.z)
            st_root.GetRootLayer().subLayerPaths = ["./table.usda", "./props.usda"]
            st_root.Save()

            # Cross-layer render audit
            rep = bvh_audit.audit_stage(
                tdp / "scene.usda", mode="render", scope="cross-layer", min_depth_m=0.005, critical_depth_m=0.020
            )
            self.assertEqual(rep["summary"], {"total": 3, "critical": 2, "warning": 1})
            by_pair = {(f["prim_a"], f["prim_b"]): f for f in rep["findings"]}

            # Verify flush cup is NOT in findings
            for k in by_pair:
                self.assertNotIn("/World/Props/FlushCup", k)

            # DeepCup -> CRITICAL mesh_intersection ~ 35 mm
            deep = next(f for f in rep["findings"] if "/World/Props/DeepCup" in (f["prim_a"], f["prim_b"]))
            self.assertEqual(deep["severity"], "CRITICAL")
            self.assertEqual(deep["kind"], "mesh_intersection")
            self.assertAlmostEqual(deep["estimated_depth_m"], 0.035, delta=0.002)

            # WarnCup -> WARNING ~ 10 mm
            warn = next(f for f in rep["findings"] if "/World/Props/WarnCup" in (f["prim_a"], f["prim_b"]))
            self.assertEqual(warn["severity"], "WARNING")
            self.assertAlmostEqual(warn["estimated_depth_m"], 0.010, delta=0.002)

            # BuriedCube -> CRITICAL containment
            buried = next(f for f in rep["findings"] if "/World/Props/BuriedCube" in (f["prim_a"], f["prim_b"]))
            self.assertEqual(buried["severity"], "CRITICAL")
            self.assertEqual(buried["kind"], "containment")

            # Collider audit catches DeepCup_col <-> Top_col and returns exit code 1 with --fail-on critical
            rc = bvh_audit.main([str(tdp / "scene.usda"), "--mode", "collider", "--fail-on", "critical"])
            self.assertEqual(rc, 1)
            rc_ignored = bvh_audit.main(
                [str(tdp / "scene.usda"), "--mode", "collider", "--ignore", "DeepCup", "--fail-on", "critical"]
            )
            self.assertEqual(rc_ignored, 0)

            # scope=all additionally catches IntraA <-> IntraB inside props.usda
            rep_all = bvh_audit.audit_stage(tdp / "scene.usda", mode="render", scope="all", min_depth_m=0.005)
            self.assertEqual(rep_all["summary"]["total"], 4)

    def test_empty_usd_stage_returns_zero_findings(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.usda"
            st = Usd.Stage.CreateNew(str(p))
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
            st.Save()
            rep = bvh_audit.audit_stage(p)
            self.assertEqual(rep["meshes_audited"], 0)
            self.assertEqual(rep["summary"]["total"], 0)

    @unittest.skipUnless((OFFICE_SCENE / "usd/scene.usda").is_file(), "real_scene1_office USD not present")
    def test_real_scene1_office_smoke(self):
        rep = bvh_audit.audit_stage(OFFICE_SCENE, mode="render", scope="cross-layer")
        self.assertGreater(rep["meshes_audited"], 50)
        self.assertEqual(rep["summary"]["critical"], 0)

    def test_cross_layer_handles_referenced_assets_with_same_basename_and_scene_overrides(self):
        """Two different scene layers referencing separate `object.usdz` files (same basename!) MUST still be
        audited as cross-layer, and an `over` in `scene.usda` must NOT mask their defining sublayers."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Two separate external asset files that both happen to be named `object.usda`
            (tdp / "asset_a").mkdir()
            st_a = Usd.Stage.CreateNew(str(tdp / "asset_a/object.usda"))
            UsdGeom.SetStageUpAxis(st_a, UsdGeom.Tokens.z)
            r_a = UsdGeom.Xform.Define(st_a, "/root")
            st_a.SetDefaultPrim(r_a.GetPrim())
            _add_usd_box(st_a, "/root/model", (0.0, 0.0, 0.0), (0.2, 0.2, 0.2))
            st_a.Save()

            (tdp / "asset_b").mkdir()
            st_b = Usd.Stage.CreateNew(str(tdp / "asset_b/object.usda"))
            UsdGeom.SetStageUpAxis(st_b, UsdGeom.Tokens.z)
            r_b = UsdGeom.Xform.Define(st_b, "/root")
            st_b.SetDefaultPrim(r_b.GetPrim())
            _add_usd_box(st_b, "/root/model", (0.05, 0.05, 0.05), (0.25, 0.25, 0.25))
            st_b.Save()

            # Layer 1: background.usda places asset_a
            st_bg = Usd.Stage.CreateNew(str(tdp / "background.usda"))
            UsdGeom.SetStageUpAxis(st_bg, UsdGeom.Tokens.z)
            r_bg = UsdGeom.Xform.Define(st_bg, "/Background")
            st_bg.SetDefaultPrim(r_bg.GetPrim())
            p_a = UsdGeom.Xform.Define(st_bg, "/Background/ItemA").GetPrim()
            p_a.GetReferences().AddReference("./asset_a/object.usda")
            st_bg.Save()

            # Layer 2: props.usda places asset_b (overlapping asset_a by 150 mm!)
            st_pr = Usd.Stage.CreateNew(str(tdp / "props.usda"))
            UsdGeom.SetStageUpAxis(st_pr, UsdGeom.Tokens.z)
            r_pr = UsdGeom.Xform.Define(st_pr, "/Props")
            st_pr.SetDefaultPrim(r_pr.GetPrim())
            p_b = UsdGeom.Xform.Define(st_pr, "/Props/ItemB").GetPrim()
            p_b.GetReferences().AddReference("./asset_b/object.usda")
            st_pr.Save()

            # Composed scene.usda referencing background.usda and props.usda (like demo_scene!)
            st_sc = Usd.Stage.CreateNew(str(tdp / "scene.usda"))
            UsdGeom.SetStageUpAxis(st_sc, UsdGeom.Tokens.z)
            UsdGeom.Xform.Define(st_sc, "/World")
            bg_ref = UsdGeom.Xform.Define(st_sc, "/World/Background").GetPrim()
            bg_ref.GetReferences().AddReference("./background.usda")
            pr_ref = UsdGeom.Xform.Define(st_sc, "/World/Props").GetPrim()
            pr_ref.GetReferences().AddReference("./props.usda")
            st_sc.Save()

            rep = bvh_audit.audit_stage(tdp / "scene.usda", mode="render", scope="cross-layer")
            self.assertEqual(sorted(rep["layers"]), ["background.usda", "props.usda"])
            self.assertEqual(rep["summary"]["critical"], 1, rep)

    def test_open_single_sided_ceiling_sheet_does_not_false_positive_containment(self):
        """An open single-sided subdivided ceiling plane above a box has NO enclosed volume and MUST NOT
        trigger parity-raycast containment or coplanar overlap."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            st_bg = Usd.Stage.CreateNew(str(tdp / "bg.usda"))
            UsdGeom.SetStageUpAxis(st_bg, UsdGeom.Tokens.z)
            # Open single-sided tilted/stepped ceiling sheet (8 tris, open boundary) spanning z in [0.0, 2.0]
            # Wait: a 2x2 grid sheet at z=2.0 plus a single vertical skirt at x=2.0 gives 3D AABB [0,2]^3
            # while remaining completely OPEN (not watertight)!
            pts = [
                Gf.Vec3f(0, 0, 2),
                Gf.Vec3f(1, 0, 2),
                Gf.Vec3f(2, 0, 2),
                Gf.Vec3f(0, 1, 2),
                Gf.Vec3f(1, 1, 2),
                Gf.Vec3f(2, 1, 2),
                Gf.Vec3f(0, 2, 2),
                Gf.Vec3f(1, 2, 2),
                Gf.Vec3f(2, 2, 2),
                Gf.Vec3f(2, 0, 0),
                Gf.Vec3f(2, 2, 0),
            ]
            tris = [
                0,
                1,
                4,
                0,
                4,
                3,
                1,
                2,
                5,
                1,
                5,
                4,
                3,
                4,
                7,
                3,
                7,
                6,
                4,
                5,
                8,
                4,
                8,
                7,
                2,
                9,
                10,
                2,
                10,
                8,
            ]
            m = UsdGeom.Mesh.Define(st_bg, "/World/Bg/OpenSheet")
            m.CreatePointsAttr(pts)
            m.CreateFaceVertexCountsAttr([3] * 10)
            m.CreateFaceVertexIndicesAttr(tris)
            st_bg.Save()

            st_pr = Usd.Stage.CreateNew(str(tdp / "pr.usda"))
            UsdGeom.SetStageUpAxis(st_pr, UsdGeom.Tokens.z)
            # Small box floating cleanly in open air below the open ceiling sheet and away from the skirt!
            _add_usd_box(st_pr, "/World/Props/FloatingBox", (0.4, 0.4, 0.4), (0.8, 0.8, 0.8))
            st_pr.Save()

            st_root = Usd.Stage.CreateNew(str(tdp / "scene.usda"))
            UsdGeom.SetStageUpAxis(st_root, UsdGeom.Tokens.z)
            st_root.GetRootLayer().subLayerPaths = ["./bg.usda", "./pr.usda"]
            st_root.Save()

            rep = bvh_audit.audit_stage(tdp / "scene.usda", mode="render", scope="cross-layer")
            self.assertEqual(rep["summary"]["total"], 0, rep)

    def test_rotated_enclosing_box_catches_containment_and_disabled_collider_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            st_bg = Usd.Stage.CreateNew(str(tdp / "bg.usda"))
            UsdGeom.SetStageUpAxis(st_bg, UsdGeom.Tokens.z)
            # Big cube [-1, 1]^3 rotated 45 deg around Z -> its triangles' AABBs overlap the interior box,
            # or a rotated box [-2, 2]^3 with small cube [-0.2, 0.2]^3 strictly inside!
            big = _add_usd_box(st_bg, "/World/Bg/RotCab", (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))
            big.AddRotateZOp().Set(45.0)
            # Also a disabled collider that MUST be ignored in collider mode
            dis = _add_usd_box(st_bg, "/World/Bg/DisabledCol", (5.0, 5.0, 0.0), (6.0, 6.0, 1.0), collider=True)
            UsdPhysics.CollisionAPI(dis.GetPrim()).CreateCollisionEnabledAttr(False)
            st_bg.Save()

            st_pr = Usd.Stage.CreateNew(str(tdp / "pr.usda"))
            UsdGeom.SetStageUpAxis(st_pr, UsdGeom.Tokens.z)
            _add_usd_box(st_pr, "/World/Props/TinyInside", (-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
            _add_usd_box(st_pr, "/World/Props/OverlapDisabled", (5.2, 5.2, 0.2), (5.8, 5.8, 0.8), collider=True)
            st_pr.Save()

            st_root = Usd.Stage.CreateNew(str(tdp / "scene.usda"))
            UsdGeom.SetStageUpAxis(st_root, UsdGeom.Tokens.z)
            st_root.GetRootLayer().subLayerPaths = ["./bg.usda", "./pr.usda"]
            st_root.Save()

            rep_r = bvh_audit.audit_stage(tdp / "scene.usda", mode="render", scope="cross-layer")
            self.assertEqual(rep_r["summary"]["critical"], 1, rep_r)
            self.assertEqual(rep_r["findings"][0]["kind"], "containment")

            rep_c = bvh_audit.audit_stage(tdp / "scene.usda", mode="collider", scope="cross-layer")
            self.assertEqual(rep_c["summary"]["total"], 0, rep_c)

    def test_usd_cube_primitive_audited_across_layers(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            st_a = Usd.Stage.CreateNew(str(tdp / "a.usda"))
            UsdGeom.SetStageUpAxis(st_a, UsdGeom.Tokens.z)
            ca = UsdGeom.Cube.Define(st_a, "/World/A/BoxA")
            ca.CreateSizeAttr(0.4)
            st_a.Save()

            st_b = Usd.Stage.CreateNew(str(tdp / "b.usda"))
            UsdGeom.SetStageUpAxis(st_b, UsdGeom.Tokens.z)
            cb = UsdGeom.Cube.Define(st_b, "/World/B/BoxB")
            cb.CreateSizeAttr(0.4)
            cb.AddTranslateOp().Set(Gf.Vec3d(0.2, 0.0, 0.0))
            st_b.Save()

            st_root = Usd.Stage.CreateNew(str(tdp / "scene.usda"))
            UsdGeom.SetStageUpAxis(st_root, UsdGeom.Tokens.z)
            st_root.GetRootLayer().subLayerPaths = ["./a.usda", "./b.usda"]
            st_root.Save()

            rep = bvh_audit.audit_stage(tdp / "scene.usda", mode="render", scope="cross-layer")
            self.assertEqual(rep["summary"]["critical"], 1, rep)

    def test_tilted_flush_contact_rejected_and_tilted_penetration_accurate(self):
        """A tilted float32 flush contact must NOT inflate into a multi-mm CRITICAL via tilted AABB/chord depth,
        while a genuine 5 mm penetration along a 55-deg plane must report ~5 mm (not 20+ mm)."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Layer A: 60x60x10 mm plate tilted 55 deg around X
            st_a = Usd.Stage.CreateNew(str(tdp / "a.usda"))
            UsdGeom.SetStageUpAxis(st_a, UsdGeom.Tokens.z)
            plate = _add_usd_box(st_a, "/World/A/TiltedPlate", (-0.030, -0.030, -0.005), (0.030, 0.030, 0.005))
            plate.AddRotateXOp().Set(55.0)
            st_a.Save()

            # Layer B:
            # 1) Small emblem sitting flush at local z=+0.005 with a tiny 10 nm (-1e-8 m) float32 graze -> MUST BE 0
            # 2) Shallow 0.1 mm surface sticker at local z=+0.0049 (< min_depth_m=0.3 mm) -> MUST BE 0
            # 3) Real 5.0 mm penetrating peg at local z=0.000..0.020 -> MUST report ~5.0 mm (not 18+ mm!)
            st_b = Usd.Stage.CreateNew(str(tdp / "b.usda"))
            UsdGeom.SetStageUpAxis(st_b, UsdGeom.Tokens.z)
            emblem = _add_usd_box(st_b, "/World/B/FlushEmblem", (-0.004, -0.004, 0.005 - 1e-8), (0.004, 0.004, 0.007))
            emblem.AddRotateXOp().Set(55.0)
            decal = _add_usd_box(st_b, "/World/B/ShallowDecal", (-0.020, -0.020, 0.0049), (0.020, 0.020, 0.0054))
            decal.AddRotateXOp().Set(55.0)
            peg = _add_usd_box(st_b, "/World/B/RealPeg", (0.008, 0.008, 0.000), (0.018, 0.018, 0.020))
            peg.AddRotateXOp().Set(55.0)
            st_b.Save()

            st_root = Usd.Stage.CreateNew(str(tdp / "scene.usda"))
            UsdGeom.SetStageUpAxis(st_root, UsdGeom.Tokens.z)
            st_root.GetRootLayer().subLayerPaths = ["./a.usda", "./b.usda"]
            st_root.Save()

            rep = bvh_audit.audit_stage(
                tdp / "scene.usda", mode="render", scope="cross-layer", min_depth_m=0.0003, critical_depth_m=0.002
            )
            self.assertEqual(rep["summary"]["total"], 1, rep)
            f = rep["findings"][0]
            self.assertIn("/World/B/RealPeg", (f["prim_a"], f["prim_b"]))
            self.assertAlmostEqual(f["estimated_depth_m"], 0.005, delta=0.0006)


if __name__ == "__main__":
    unittest.main()
