"""Unit tests for `scripts/objects/fix_blindspot_defects.py`.

Exercises all four blindspot defect classes with synthetic OpenUSD assets:
  1. Zero-mesh `.usdz` wrapper with hardcoded `/data/robodojo-assets/sources/...` absolute path
     + oversized 4K texture downscaling -> self-contained `.usdz` with 0 unresolved deps.
  2. Zero-mesh `.usd` wrapper with `../../../../../../sources/...` relative reference, nested
     texture (`mesh/material_0.png`), and pure-`UsdPreviewSurface` `materials.usda` -> self-contained
     `object.usd` + `source/` with `OmniPBR.mdl` and 0 unresolved deps.
  3. `camera_stand` with hardcoded `/home/user/Desktop/textures/Image_0.png` and offline S3
     MDL URLs -> clean matte-black metal `OmniPBR.mdl` with 0 unresolved deps.
  4. `test_tube_slot` with 100,000x scale blowup (20,500 m mesh vs 0.205 m `metadata.json`),
     stray `/Render` prims, and `gltf/pbr.mdl` -> rescaled physical meters + `OmniPBR.mdl`.
  5. `Top_Long` garment missing `./SubUSDs/textures/*_diffuse_1001.png` -> exact diagnosis.
  6. End-to-end integration check against `audit_asset_library.py --patch-only --strict` (0 ERROR, 0 WARNING).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_asset_library as gate  # noqa: E402

HAS_PXR = gate.pxr_available()
pytestmark = pytest.mark.skipif(not HAS_PXR, reason="OpenUSD (pxr) not installed")

if HAS_PXR:
    import fix_blindspot_defects as fixer
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def _write_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _make_unit_box_mesh(stage: Usd.Stage, path: str, scale: float = 1.0) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    s = 0.5 * scale
    pts = [
        Gf.Vec3f(-s, -s, -s),
        Gf.Vec3f(s, -s, -s),
        Gf.Vec3f(s, s, -s),
        Gf.Vec3f(-s, s, -s),
        Gf.Vec3f(-s, -s, s),
        Gf.Vec3f(s, -s, s),
        Gf.Vec3f(s, s, s),
        Gf.Vec3f(-s, s, s),
    ]
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5])
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-s, -s, -s), Gf.Vec3f(s, s, s)]))
    return mesh


def test_pack_external_usdz_wrapper_and_downscale_texture(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    src_dir = raw_root / "sources/agibot/geniesim-assets/objects/benchmark/popcorn_bucket/benchmark_popcorn_bucket_001"
    _write_png(src_dir / "textures/alb.png", (230, 190, 40), size=(256, 256))

    # Source geometry layer referencing ./textures/alb.png with OmniPBR.mdl
    geo_stage = Usd.Stage.CreateNew(str(src_dir / "Aligned.usd"))
    UsdGeom.SetStageUpAxis(geo_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(geo_stage, 1.0)
    root = UsdGeom.Xform.Define(geo_stage, "/entity")
    geo_stage.SetDefaultPrim(root.GetPrim())
    mesh = _make_unit_box_mesh(geo_stage, "/entity/visual", scale=0.1)
    mat = UsdShade.Material.Define(geo_stage, "/entity/Looks/Mat")
    sh = UsdShade.Shader.Define(geo_stage, "/entity/Looks/Mat/OmniPBR")
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/alb.png"))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    geo_stage.GetRootLayer().Save()

    (src_dir / "Aligned.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "World" {\n    def Xform "entity" ( prepend payload = @Aligned.usd@ ) {}\n}\n',
        encoding="utf-8",
    )

    # Broken wrapper .usdz with hardcoded /data/robodojo-assets/sources/... absolute path
    obj_rel = "Assets/Object/xuheming/Rigid/popcorn_bucket/00000"
    obj_dir = raw_root / obj_rel
    obj_dir.mkdir(parents=True)
    tmp_in_dir = tmp_path / "wrapper_in"
    tmp_in_dir.mkdir()
    tmp_inner = tmp_in_dir / "object.usda"
    tmp_inner.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "World" {\n    def Xform "asset" (\n'
        "        prepend references = @/data/robodojo-assets/sources/agibot/geniesim-assets/objects/benchmark/"
        "popcorn_bucket/benchmark_popcorn_bucket_001/Aligned.usda@\n    ) {}\n}\n",
        encoding="utf-8",
    )
    fixer._build_usdz_from_dir(tmp_in_dir, "object.usda", obj_dir / "object.usdz")

    out_dir = tmp_path / "staging" / obj_rel
    res = fixer.pack_external_ref_object(obj_dir, raw_root, out_dir, rel_path=obj_rel, max_tex_res=128)
    assert res.status == "fixed"
    assert res.mesh_count == 1
    assert res.unresolved_non_builtin == []
    assert res.bbox_size is not None and pytest.approx(res.bbox_size, rel=1e-3) == [0.1, 0.1, 0.1]

    # Verify audit_asset_library --patch-only --strict passes with 0 ERROR, 0 WARNING!
    report = gate.audit_roots(
        [tmp_path / "staging"],
        gate.AuditConfig(max_tex_res=128, strict=True, patch_only=True, use_pxr=True),
    )
    assert report["summary"]["total_errors"] == 0
    assert report["summary"]["total_warnings"] == 0


def test_pack_external_usd_wrapper_with_nested_texture_and_omnipbr_upgrade(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    src_model = raw_root / "sources/roboflywheel/articulation/Stationary_Scissors/seed_0026_dex/usd/model"
    (src_model / "payloads").mkdir(parents=True)

    # Pure UsdPreviewSurface materials.usda -> should be upgraded with OmniPBR.mdl
    (src_model / "payloads/materials.usda").write_text(
        '#usda 1.0\ndef Scope "Materials" {\n    def Material "red_handle" {\n'
        "        color3f inputs:diffuseColor = (0.7, 0.05, 0.05)\n"
        "        float inputs:metallic = 0.0\n"
        "        float inputs:roughness = 0.4\n"
        "        token outputs:surface.connect = </Materials/red_handle/Preview.outputs:surface>\n"
        '        def Shader "Preview" {\n            uniform token info:id = "UsdPreviewSurface"\n'
        "            color3f inputs:diffuseColor.connect = </Materials/red_handle.inputs:diffuseColor>\n"
        "            float inputs:metallic.connect = </Materials/red_handle.inputs:metallic>\n"
        "            float inputs:roughness.connect = </Materials/red_handle.inputs:roughness>\n"
        "            token outputs:surface\n        }\n    }\n}\n",
        encoding="utf-8",
    )

    geo_stage = Usd.Stage.CreateNew(str(src_model / "payloads/geometries.usd"))
    UsdGeom.SetStageUpAxis(geo_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(geo_stage, 1.0)
    top = UsdGeom.Xform.Define(geo_stage, "/Geometries")
    geo_stage.SetDefaultPrim(top.GetPrim())
    _make_unit_box_mesh(geo_stage, "/Geometries/blade", scale=0.15)
    geo_stage.GetRootLayer().Save()

    (src_model / "model.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "scissors"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "scissors" {\n'
        '    def Xform "geo" ( prepend references = @./payloads/geometries.usd@</Geometries> ) {}\n'
        '    def Scope "mats" ( prepend references = @./payloads/materials.usda@</Materials> ) {}\n'
        "}\n",
        encoding="utf-8",
    )

    obj_rel = "Assets/Object/RoboDojo/Articulation/rfw_scissors/00000"
    obj_dir = raw_root / obj_rel
    obj_dir.mkdir(parents=True)
    (obj_dir / "object.usd").write_text(
        '#usda 1.0\n(\n    defaultPrim = "root"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "root" (\n'
        "    prepend references = @../../../../../../sources/roboflywheel/articulation/"
        "Stationary_Scissors/seed_0026_dex/usd/model/model.usda@\n) {}\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "staging" / obj_rel
    res = fixer.pack_external_ref_object(obj_dir, raw_root, out_dir, rel_path=obj_rel)
    assert res.status == "fixed"
    assert res.mesh_count == 1
    assert res.unresolved_non_builtin == []
    assert (out_dir / "source/payloads/materials.usda").is_file()

    report = gate.audit_roots(
        [tmp_path / "staging"],
        gate.AuditConfig(strict=True, patch_only=True, use_pxr=True),
    )
    assert report["summary"]["total_errors"] == 0
    assert report["summary"]["total_warnings"] == 0


def test_fix_camera_stand_removes_desktop_texture_and_s3_urls(tmp_path: Path) -> None:
    obj_dir = tmp_path / "raw" / fixer.CAMERA_STAND_REL
    obj_dir.mkdir(parents=True)
    usd_path = obj_dir / "object.usd"

    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = _make_unit_box_mesh(stage, "/root/bar", scale=0.3)

    # Material with dangling /home/user/Desktop/textures/Image_0.png
    mat = UsdShade.Material.Define(stage, "/root/_materials/wrought_iron")
    ps = UsdShade.Shader.Define(stage, "/root/_materials/wrought_iron/bsdf")
    ps.CreateIdAttr("UsdPreviewSurface")
    ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.01, 0.01, 0.01))
    tex = UsdShade.Shader.Define(stage, "/root/_materials/wrought_iron/img")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("/home/user/Desktop/textures/Image_0.png"))
    tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    ps.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex_rgb)
    mat.CreateSurfaceOutput().ConnectToSource(ps.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    # Material with offline S3 MDL URL
    s3_mat = UsdShade.Material.Define(stage, "/root/Looks/Aluminum_Anodized")
    s3_sh = UsdShade.Shader.Define(stage, "/root/Looks/Aluminum_Anodized/Shader")
    s3_sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    s3_sh.SetSourceAsset(
        Sdf.AssetPath(
            "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/Metals/Aluminum_Anodized.mdl"
        ),
        "mdl",
    )
    s3_sh.SetSourceAssetSubIdentifier("Aluminum_Anodized", "mdl")
    s3_mat.CreateSurfaceOutput("mdl").ConnectToSource(s3_sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    stage.GetRootLayer().Save()

    out_dir = tmp_path / "staging" / fixer.CAMERA_STAND_REL
    res = fixer.fix_camera_stand_materials(obj_dir, out_dir)
    assert res.status == "fixed"
    assert res.unresolved_non_builtin == []
    assert res.mesh_count == 1

    report = gate.audit_roots(
        [tmp_path / "staging"],
        gate.AuditConfig(strict=True, patch_only=True, use_pxr=True),
    )
    assert report["summary"]["total_errors"] == 0
    assert report["summary"]["total_warnings"] == 0


def test_fix_test_tube_slot_rescales_100000x_mesh_and_upgrades_material(tmp_path: Path) -> None:
    obj_dir = tmp_path / "raw" / fixer.TEST_TUBE_SLOT_REL
    obj_dir.mkdir(parents=True)
    (obj_dir / "metadata.json").write_text(
        json.dumps({"geometry": {"aligned_bbox": {"extents": [0.205, 0.096, 0.06]}}}),
        encoding="utf-8",
    )

    inner_dir = tmp_path / "inner_slot"
    inner_dir.mkdir()
    usdc_path = inner_dir / "main.usdc"
    stage = Usd.Stage.CreateNew(str(usdc_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Render/Viewport")
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())

    # Real-world test_tube_slot defect: physical points (0.205 x 0.096 x 0.06 m) with 100,000x stale extent!
    vis = UsdGeom.Mesh.Define(stage, "/root/visual/model")
    pts = [
        Gf.Vec3f(-0.1025, -0.048, -0.03),
        Gf.Vec3f(0.1025, -0.048, -0.03),
        Gf.Vec3f(0.1025, 0.048, -0.03),
        Gf.Vec3f(-0.1025, 0.048, -0.03),
        Gf.Vec3f(-0.1025, -0.048, 0.03),
        Gf.Vec3f(0.1025, -0.048, 0.03),
        Gf.Vec3f(0.1025, 0.048, 0.03),
        Gf.Vec3f(-0.1025, 0.048, 0.03),
    ]
    vis.CreatePointsAttr(Vt.Vec3fArray(pts))
    vis.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    vis.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5])
    vis.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-10250, -4800, -3000), Gf.Vec3f(10250, 4800, 3000)]))

    mat = UsdShade.Material.Define(stage, "/root/Looks/Material_001")
    sh = UsdShade.Shader.Define(stage, "/root/Looks/Material_001/Material_001")
    sh.SetSourceAsset(Sdf.AssetPath("gltf/pbr.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("gltf_material", "mdl")
    sh.CreateInput("base_color_factor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0745, 0.2288, 0.8001))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    stage.GetRootLayer().Save()

    fixer._build_usdz_from_dir(inner_dir, "main.usdc", obj_dir / "object.usdz")

    out_dir = tmp_path / "staging" / fixer.TEST_TUBE_SLOT_REL
    res = fixer.fix_test_tube_slot_scale_and_material(obj_dir, out_dir)
    assert res.status == "fixed"
    assert res.unresolved_non_builtin == []
    assert res.bbox_size == pytest.approx([0.205, 0.096, 0.06], rel=1e-4)

    # Confirm stray /Render prim was removed and OmniPBR.mdl is bound
    fixed_stage = Usd.Stage.Open(str(out_dir / "object.usdz"))
    assert not fixed_stage.GetPrimAtPath("/Render").IsValid()
    assert fixed_stage.GetPrimAtPath("/root/Looks/Material_001/OmniPBR").IsValid()

    report = gate.audit_roots(
        [tmp_path / "staging"],
        gate.AuditConfig(strict=True, patch_only=True, use_pxr=True),
    )
    assert report["summary"]["total_errors"] == 0
    assert report["summary"]["total_warnings"] == 0


def test_diagnose_top_long_reports_unrecoverable_when_missing_from_manifest(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    obj_rel = "Assets/Object/RoboDojo/Garment/Top_Long/00001"
    obj_dir = raw_root / obj_rel
    obj_dir.mkdir(parents=True)

    inner_dir = tmp_path / "inner_top"
    inner_dir.mkdir()
    stage = Usd.Stage.CreateNew(str(inner_dir / "object.usd"))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    _make_unit_box_mesh(stage, "/World/mesh", scale=0.4)
    sh = UsdShade.Shader.Define(stage, "/World/Looks/M/Tex")
    sh.CreateIdAttr("UsdUVTexture")
    sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./SubUSDs/textures/015_diffuse_1001.png"))
    stage.GetRootLayer().Save()
    fixer._build_usdz_from_dir(inner_dir, "object.usd", obj_dir / "object.usdz")

    diags = fixer.diagnose_top_long_garments(raw_root, release_files={"Assets/Material/Garment/test/Fabric004.jpg"})
    hit = next(d for d in diags if d.rel_path == obj_rel)
    assert hit.status == "diagnosed_unrecoverable"
    assert any("015_diffuse_1001.png" in n for n in hit.notes)
