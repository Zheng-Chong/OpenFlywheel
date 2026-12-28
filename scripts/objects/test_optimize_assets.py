"""Pure-CPU unit tests for scripts/objects/optimize_assets.py."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
import pytest

from scripts.objects import optimize_assets as oa


def _make_noise_rgb(w: int, h: int, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_sphere_mesh(
    n_lat: int = 56, n_lon: int = 56, radius: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a closed triangulated UV sphere with ~6k triangles."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    for i in range(n_lat + 1):
        v = i / n_lat
        theta = v * np.pi
        for j in range(n_lon + 1):
            u = j / n_lon
            phi = u * 2.0 * np.pi
            x = radius * np.sin(theta) * np.cos(phi)
            y = radius * np.sin(theta) * np.sin(phi)
            z = radius * np.cos(theta)
            verts.append([x, y, z])
            uvs.append([u, v])
    tris: list[list[int]] = []
    stride = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * stride + j
            b = a + 1
            c = a + stride
            d = c + 1
            if i != 0:
                tris.append([a, c, b])
            if i != n_lat - 1:
                tris.append([b, c, d])
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32), np.asarray(uvs, dtype=np.float32)


def _write_simple_unpacked_asset(
    asset_dir: Path,
    *,
    size_m: list[float],
    with_alpha: bool = False,
    with_unbound_mat: bool = True,
    with_unused_file: bool = True,
    tex_res: int = 1536,
) -> Path:
    """Create a synthetic unpacked USD asset with albedo, normal, roughness, ORM, and junk files."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = asset_dir / "textures"
    tex_dir.mkdir(exist_ok=True)

    # Albedo
    albedo = _make_noise_rgb(tex_res, tex_res, seed=1)
    if with_alpha:
        alpha = np.full((tex_res, tex_res), 255, dtype=np.uint8)
        alpha[: tex_res // 4, : tex_res // 4] = 0
        albedo = albedo.convert("RGBA")
        albedo.putalpha(Image.fromarray(alpha, mode="L"))
    albedo.save(tex_dir / "base_color.png")

    # Normal map (tangent space blue-dominant)
    norm_arr = np.zeros((tex_res, tex_res, 3), dtype=np.uint8)
    norm_arr[:, :, 0] = 128
    norm_arr[:, :, 1] = 135
    norm_arr[:, :, 2] = 250
    Image.fromarray(norm_arr, mode="RGB").save(tex_dir / "surface_normal.png")

    # Roughness saved inefficiently as RGB PNG
    rough_g = np.linspace(40, 200, tex_res, dtype=np.uint8)[None, :].repeat(tex_res, axis=0)
    Image.fromarray(np.stack([rough_g, rough_g, rough_g], axis=-1), mode="RGB").save(tex_dir / "surface_roughness.png")

    # Packed ORM (distinct R, G, B channels)
    orm = np.zeros((tex_res, tex_res, 3), dtype=np.uint8)
    orm[:, :, 0] = 240
    orm[:, :, 1] = 120
    orm[:, :, 2] = 10
    Image.fromarray(orm, mode="RGB").save(tex_dir / "surface_ORM.png")

    # Unbound material texture + completely unreferenced texture
    if with_unbound_mat:
        _make_noise_rgb(512, 512, seed=9).save(tex_dir / "orphan_mat.png")
    if with_unused_file:
        _make_noise_rgb(512, 512, seed=10).save(tex_dir / "junk_unused.png")

    # Build USDA stage
    usd_path = asset_dir / "object.usd"
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, "/root/visual")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(0, 1)])

    # Active bound material
    mat = UsdShade.Material.Define(stage, "/root/Looks/MainMat")
    sh = UsdShade.Shader.Define(stage, "/root/Looks/MainMat/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

    for name, fname, inp_name, out_name, cs in [
        ("AlbedoTex", "./textures/base_color.png", "diffuseColor", "rgb", "sRGB"),
        ("NormalTex", "./textures/surface_normal.png", "normal", "rgb", "raw"),
        ("RoughTex", "./textures/surface_roughness.png", "roughness", "r", "raw"),
        ("OrmTex", "./textures/surface_ORM.png", "occlusion", "r", "raw"),
    ]:
        tex = UsdShade.Shader.Define(stage, f"/root/Looks/MainMat/{name}")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(fname))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cs)
        out_t = Sdf.ValueTypeNames.Float3 if out_name == "rgb" else Sdf.ValueTypeNames.Float
        tex_out = tex.CreateOutput(out_name, out_t)
        inp_t = (
            Sdf.ValueTypeNames.Color3f
            if inp_name == "diffuseColor"
            else (Sdf.ValueTypeNames.Normal3f if inp_name == "normal" else Sdf.ValueTypeNames.Float)
        )
        sh.CreateInput(inp_name, inp_t).ConnectToSource(tex_out)

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    if with_unbound_mat:
        umat = UsdShade.Material.Define(stage, "/root/Looks/OrphanMat")
        ush = UsdShade.Shader.Define(stage, "/root/Looks/OrphanMat/Shader")
        ush.CreateIdAttr("UsdPreviewSurface")
        utex = UsdShade.Shader.Define(stage, "/root/Looks/OrphanMat/Tex")
        utex.CreateIdAttr("UsdUVTexture")
        utex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/orphan_mat.png"))
        ush.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            utex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        umat.CreateSurfaceOutput().ConnectToSource(ush.ConnectableAPI(), "surface")

    # Physics material MUST NEVER be pruned even if unbound visually
    pmat = UsdShade.Material.Define(stage, "/root/PhysicsMaterials/contact_mat")
    UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())

    stage.GetRootLayer().Save()

    (asset_dir / "metadata.json").write_text(
        json.dumps({"physics": {"size": size_m, "mass": 0.2}}, indent=2),
        encoding="utf-8",
    )
    (asset_dir / "description.json").write_text(json.dumps({"category": "test"}), encoding="utf-8")
    return asset_dir


# =============================================================================
# Tier 1 Tests
# =============================================================================


def test_tier1_prunes_unused_and_encodes_channels_safely(tmp_path: Path) -> None:
    src = _write_simple_unpacked_asset(
        tmp_path / "in" / "Rigid" / "cup" / "00000",
        size_m=[0.12, 0.12, 0.15],  # <= 0.30 m -> 1024 px cap
        with_alpha=False,
        with_unbound_mat=True,
        with_unused_file=True,
        tex_res=1536,
    )
    out = tmp_path / "out" / "Rigid" / "cup" / "00000"
    rep = oa.optimize_asset_dir(src, out, oa.OptimizeConfig(tier1=True, tier2=False))

    assert rep.tex_res_cap == 1024
    assert rep.unresolved_local_deps == []
    assert rep.opt_bytes < rep.orig_bytes
    assert "/root/Looks/OrphanMat" in rep.pruned_materials
    assert "/root/PhysicsMaterials/contact_mat" not in rep.pruned_materials
    assert any("orphan_mat.png" in f for f in rep.pruned_files)
    assert any("junk_unused.png" in f for f in rep.pruned_files)

    # Albedo converted to JPEG and downsampled to 1024x1024
    assert (out / "textures" / "base_color.jpg").is_file()
    assert not (out / "textures" / "base_color.png").exists()
    with Image.open(out / "textures" / "base_color.jpg") as im:
        assert im.size == (1024, 1024)
        assert im.mode == "RGB"

    # Normal map stays 8-bit RGB PNG (NEVER JPEG)
    assert (out / "textures" / "surface_normal.png").is_file()
    assert not (out / "textures" / "surface_normal.jpg").exists()
    with Image.open(out / "textures" / "surface_normal.png") as im:
        assert im.size == (1024, 1024)
        assert im.mode == "RGB"

    # Grayscale roughness converted to single-channel L PNG
    with Image.open(out / "textures" / "surface_roughness.png") as im:
        assert im.size == (1024, 1024)
        assert im.mode == "L"

    # Packed ORM keeps RGB 3-channel mode
    with Image.open(out / "textures" / "surface_ORM.png") as im:
        assert im.size == (1024, 1024)
        assert im.mode == "RGB"

    # USD layer converted to binary crate format and references updated to .jpg
    assert (out / "object.usd").read_bytes().startswith(b"PXR-USDC")
    stage = Usd.Stage.Open(str(out / "object.usd"))
    albedo_sh = UsdShade.Shader(stage.GetPrimAtPath("/root/Looks/MainMat/AlbedoTex"))
    assert albedo_sh.GetInput("file").Get().path == "./textures/base_color.jpg"


def test_tier1_preserves_meaningful_alpha_as_png_and_large_res_cap(tmp_path: Path) -> None:
    src = _write_simple_unpacked_asset(
        tmp_path / "in" / "Rigid" / "table" / "00000",
        size_m=[1.2, 0.8, 0.75],  # > 0.30 m -> 2048 px cap
        with_alpha=True,
        with_unbound_mat=False,
        with_unused_file=False,
        tex_res=512,
    )
    out = tmp_path / "out" / "Rigid" / "table" / "00000"
    rep = oa.optimize_asset_dir(src, out, oa.OptimizeConfig(tier1=True, tier2=False))

    assert rep.tex_res_cap == 2048
    assert rep.unresolved_local_deps == []
    # Alpha albedo MUST remain RGBA PNG (never JPEG)
    assert (out / "textures" / "base_color.png").is_file()
    assert not (out / "textures" / "base_color.jpg").exists()
    with Image.open(out / "textures" / "base_color.png") as im:
        assert im.mode == "RGBA"


def test_tier1_mdl_variant_pruning_and_usdz_repack(tmp_path: Path) -> None:
    """Modeled on RoboDojo/Rigid/block/00000: multi-variant MDL inside USDZ."""
    work = tmp_path / "build_usdz"
    (work / "SubUSDs" / "materials").mkdir(parents=True)
    (work / "SubUSDs" / "textures").mkdir(parents=True)

    # Create active textures and unused variant textures
    _make_noise_rgb(512, 512, seed=1).save(work / "SubUSDs" / "textures" / "wood_diff.png")
    _make_noise_rgb(512, 512, seed=2).save(work / "SubUSDs" / "textures" / "cubes_norm.png")
    _make_noise_rgb(512, 512, seed=3).save(work / "SubUSDs" / "textures" / "chevron_norm.png")
    _make_noise_rgb(512, 512, seed=4).save(work / "SubUSDs" / "textures" / "brickbond_norm.png")
    _make_noise_rgb(512, 512, seed=5).save(work / "SubUSDs" / "textures" / "total_junk.png")

    mdl_src = """mdl 1.5;
export material Wood_Base(
    uniform texture_2d tex_diff = texture_2d("../textures/wood_diff.png", ::tex::gamma_srgb),
    uniform texture_2d tex_norm = texture_2d("../textures/brickbond_norm.png", ::tex::gamma_linear)
) = material();

export material Wood_Chevron() = Wood_Base(
    tex_diff: texture_2d("../textures/wood_diff.png", ::tex::gamma_srgb),
    tex_norm: texture_2d("../textures/chevron_norm.png", ::tex::gamma_linear)
);

export material Wood_Cubes() = Wood_Base(
    tex_diff: texture_2d("../textures/wood_diff.png", ::tex::gamma_srgb),
    tex_norm: texture_2d("../textures/cubes_norm.png", ::tex::gamma_linear)
);
"""
    (work / "SubUSDs" / "materials" / "Wood.mdl").write_text(mdl_src, encoding="utf-8")

    # Root USDA referencing ONLY Wood.mdl::Wood_Cubes
    root_usda = work / "main.usda"
    stage = Usd.Stage.CreateNew(str(root_usda))
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    mesh = UsdGeom.Mesh.Define(stage, "/World/visual")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.2, 0, 0), Gf.Vec3f(0, 0.2, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mat = UsdShade.Material.Define(stage, "/World/Looks/Wood_Cubes")
    sh = UsdShade.Shader.Define(stage, "/World/Looks/Wood_Cubes/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("./SubUSDs/materials/Wood.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("Wood_Cubes", "mdl")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()

    src_dir = tmp_path / "in" / "Rigid" / "block" / "00000"
    src_dir.mkdir(parents=True)
    entries = [(root_usda, "main.usda")] + [
        (p, str(p.relative_to(work)).replace("\\", "/"))
        for p in sorted(work.rglob("*"))
        if p.is_file() and p != root_usda
    ]
    oa.pack_usdz(src_dir / "object.usdz", entries)
    (src_dir / "metadata.json").write_text(json.dumps({"physics": {"size": [0.2, 0.1, 0.05]}}), encoding="utf-8")

    out_dir = tmp_path / "out" / "Rigid" / "block" / "00000"
    rep = oa.optimize_asset_dir(src_dir, out_dir, oa.OptimizeConfig(tier1=True, tier2=False))

    assert rep.unresolved_local_deps == []
    assert "Wood.mdl::Wood_Chevron" in rep.pruned_mdl_variants
    with zipfile.ZipFile(out_dir / "object.usdz", "r") as zf:
        names = set(zf.namelist())
        mdl_out = zf.read("SubUSDs/materials/Wood.mdl").decode("utf-8")
    # Unused variant & junk textures pruned!
    assert "SubUSDs/textures/chevron_norm.png" not in names
    assert "SubUSDs/textures/brickbond_norm.png" not in names
    assert "SubUSDs/textures/total_junk.png" not in names
    # Active textures kept (albedo converted to .jpg and rewritten in MDL; normal stays .png)
    assert "SubUSDs/textures/wood_diff.jpg" in names
    assert "SubUSDs/textures/cubes_norm.png" in names
    assert "../textures/wood_diff.jpg" in mdl_out
    assert "Wood_Chevron" not in mdl_out


# =============================================================================
# Tier 2 & Safety Gate Tests
# =============================================================================


def _write_highpoly_rigid_asset(asset_dir: Path, *, deformable_schema: bool = False) -> Path:
    """Create a synthetic asset with a ~6k-tri visual sphere (2 material subsets) + separate collision mesh."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    verts, tris, uvs = _make_sphere_mesh(n_lat=56, n_lon=56, radius=0.15)
    assert len(tris) > 5500

    usd_path = asset_dir / "object.usd"
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())

    # Visual mesh with 2 GeomSubsets
    vmesh = UsdGeom.Mesh.Define(stage, "/root/visual")
    vmesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v.tolist()) for v in verts]))
    vmesh.CreateFaceVertexCountsAttr([3] * len(tris))
    vmesh.CreateFaceVertexIndicesAttr(tris.reshape(-1).tolist())
    st = UsdGeom.PrimvarsAPI(vmesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uvs]))

    mid = len(tris) // 2
    for sname, idx_list, color in [
        ("top_half", list(range(0, mid)), Gf.Vec3f(0.8, 0.1, 0.1)),
        ("bot_half", list(range(mid, len(tris))), Gf.Vec3f(0.1, 0.2, 0.8)),
    ]:
        mat = UsdShade.Material.Define(stage, f"/root/Looks/{sname}")
        sh = UsdShade.Shader.Define(stage, f"/root/Looks/{sname}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        sub = UsdGeom.Subset.Define(stage, f"/root/visual/{sname}")
        sub.CreateElementTypeAttr(UsdGeom.Tokens.face)
        sub.CreateFamilyNameAttr("materialBind")
        sub.CreateIndicesAttr(idx_list)
        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mat)

    if deformable_schema:
        vmesh.GetPrim().AddAppliedSchema("PhysxDeformableBodyAPI")

    # Separate Collision mesh (purpose=guide) — MUST stay 100% verbatim!
    cmesh = UsdGeom.Mesh.Define(stage, "/root/collision")
    cmesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cmesh.GetPrim())
    c_pts = [Gf.Vec3f(*v.tolist()) for v in verts[:200]]
    c_tris = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]], dtype=np.int32)
    cmesh.CreatePointsAttr(Vt.Vec3fArray(c_pts))
    cmesh.CreateFaceVertexCountsAttr([3] * len(c_tris))
    cmesh.CreateFaceVertexIndicesAttr(c_tris.reshape(-1).tolist())
    cmesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * len(c_pts)))

    stage.GetRootLayer().Save()
    (asset_dir / "metadata.json").write_text(
        json.dumps({"physics": {"size": [0.3, 0.3, 0.3], "mass": 0.3}}),
        encoding="utf-8",
    )
    return asset_dir


@pytest.mark.parametrize("kind", ["Deformable", "Garment", "Dynamic", "Fluid"])
def test_tier2_safety_gate_skips_forbidden_kinds(tmp_path: Path, kind: str) -> None:
    src = _write_highpoly_rigid_asset(tmp_path / "in" / kind / "cloth" / "00000")
    out = tmp_path / "out" / kind / "cloth" / "00000"
    rep = oa.optimize_asset_dir(src, out, oa.OptimizeConfig(tier1=True, tier2=True, force_tier2=True))
    assert rep.tier2_applied is False
    assert rep.tier2_skip_reason == f"safety_gate_kind_{kind}"
    assert rep.opt_visual_tris == rep.orig_visual_tris


def test_tier2_safety_gate_skips_deformable_schema_even_under_rigid(tmp_path: Path) -> None:
    src = _write_highpoly_rigid_asset(tmp_path / "in" / "Rigid" / "soft_toy" / "00000", deformable_schema=True)
    out = tmp_path / "out" / "Rigid" / "soft_toy" / "00000"
    rep = oa.optimize_asset_dir(src, out, oa.OptimizeConfig(tier1=True, tier2=True, force_tier2=True))
    assert rep.tier2_applied is False
    assert (
        rep.tier2_skip_reason == "safety_gate_kind_Deformable"
        or rep.tier2_skip_reason == "safety_gate_deformable_schema"
    )


def test_tier2_decimates_visual_preserves_collision_and_subsets(tmp_path: Path) -> None:
    src = _write_highpoly_rigid_asset(tmp_path / "in" / "Rigid" / "sphere_tool" / "00000")
    out = tmp_path / "out" / "Rigid" / "sphere_tool" / "00000"
    cfg = oa.OptimizeConfig(
        tier1=True,
        tier2=True,
        force_tier2=True,
        tier2_min_tris=1000,
        target_tris=1500,
        max_hausdorff_ratio=0.05,
        max_p99_ratio=0.03,
    )
    rep = oa.optimize_asset_dir(src, out, cfg)

    assert rep.tier2_applied is True
    assert rep.opt_visual_tris < rep.orig_visual_tris
    assert rep.opt_collision_tris == rep.orig_collision_tris
    assert rep.opt_bytes < rep.orig_bytes  # Crate compaction reclaims decimated arrays
    assert rep.unresolved_local_deps == []

    # Verify collision geometry is 100% bit-for-bit identical while shading normals were stripped on guide mesh
    st_in = Usd.Stage.Open(str(src / "object.usd"))
    st_out = Usd.Stage.Open(str(out / "object.usd"))
    c_in = UsdGeom.Mesh(st_in.GetPrimAtPath("/root/collision"))
    c_out = UsdGeom.Mesh(st_out.GetPrimAtPath("/root/collision"))
    assert list(c_in.GetPointsAttr().Get()) == list(c_out.GetPointsAttr().Get())
    assert list(c_in.GetFaceVertexCountsAttr().Get()) == list(c_out.GetFaceVertexCountsAttr().Get())
    assert list(c_in.GetFaceVertexIndicesAttr().Get()) == list(c_out.GetFaceVertexIndicesAttr().Get())
    assert not c_out.GetNormalsAttr().HasAuthoredValue()

    # Verify both GeomSubsets still exist and cover all decimated faces
    v_out = UsdGeom.Mesh(st_out.GetPrimAtPath("/root/visual"))
    n_out_f = len(v_out.GetFaceVertexCountsAttr().Get())
    s1 = UsdGeom.Subset(st_out.GetPrimAtPath("/root/visual/top_half")).GetIndicesAttr().Get()
    s2 = UsdGeom.Subset(st_out.GetPrimAtPath("/root/visual/bot_half")).GetIndicesAttr().Get()
    assert len(s1) > 0 and len(s2) > 0
    assert len(s1) + len(s2) == n_out_f


def test_tier2_deviation_gate_rolls_back_on_tight_threshold(tmp_path: Path) -> None:
    src = _write_highpoly_rigid_asset(tmp_path / "in" / "Rigid" / "strict_part" / "00000")
    out = tmp_path / "out" / "Rigid" / "strict_part" / "00000"
    cfg = oa.OptimizeConfig(
        tier1=True,
        tier2=True,
        force_tier2=True,
        tier2_min_tris=1000,
        target_tris=1000,
        max_hausdorff_ratio=1e-9,  # impossible threshold forces rollback
        max_p99_ratio=1e-9,
    )
    rep = oa.optimize_asset_dir(src, out, cfg)
    assert rep.tier2_applied is False
    assert rep.opt_visual_tris == rep.orig_visual_tris
    assert any(m.status == "rolled_back_deviation" for m in rep.meshes)


def test_bake_normal_and_ao_maps_produces_valid_tangent_normal_and_ao() -> None:
    v_hi, f_hi, _ = _make_sphere_mesh(n_lat=20, n_lon=20, radius=0.1)
    v_lo, f_lo, uv_lo = _make_sphere_mesh(n_lat=10, n_lon=10, radius=0.1)
    norm_img, ao_img = oa.bake_normal_and_ao_maps(v_hi, f_hi, v_lo, f_lo, uv_lo, res=128, bake_ao=True, ao_samples=4)
    assert norm_img.size == (128, 128) and norm_img.mode == "RGB"
    assert ao_img is not None and ao_img.size == (128, 128) and ao_img.mode == "L"
    arr = np.asarray(norm_img, dtype=np.float32)
    # Tangent-space normal map is overwhelmingly positive-Z (blue channel > 180 on average)
    assert float(arr[:, :, 2].mean()) > 180.0


def test_readonly_input_and_wire_baked_maps_without_preexisting_normal_input(tmp_path: Path) -> None:
    """Verify read-only (0444) source files optimize cleanly and normal/AO wiring handles null inputs."""
    src = _write_simple_unpacked_asset(
        tmp_path / "in" / "Rigid" / "ro_item" / "00000",
        size_m=[0.2, 0.2, 0.2],
        with_unbound_mat=False,
        with_unused_file=False,
        tex_res=128,
    )
    for p in src.rglob("*"):
        if p.is_file():
            p.chmod(0o444)
    out = tmp_path / "out" / "Rigid" / "ro_item" / "00000"
    try:
        rep = oa.optimize_asset_dir(src, out, oa.OptimizeConfig(tier1=True, tier2=False))
        assert rep.unresolved_local_deps == []

        # Also test _wire_baked_maps_to_material on a UsdPreviewSurface lacking `normal` and `occlusion` inputs
        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/root/visual")
        mat = UsdShade.Material.Define(stage, "/root/Looks/M")
        sh = UsdShade.Shader.Define(stage, "/root/Looks/M/PreviewSurface")
        sh.CreateIdAttr("UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        norm_p = out / "textures" / "baked_n.png"
        ao_p = out / "textures" / "baked_ao.png"
        norm_p.parent.mkdir(parents=True, exist_ok=True)
        norm_p.write_bytes(b"png")
        ao_p.write_bytes(b"png")
        oa._wire_baked_maps_to_material(stage, mesh.GetPrim(), out, out, norm_p, ao_p, "t0")
        assert sh.GetInput("normal").HasConnectedSource()
        assert sh.GetInput("occlusion").HasConnectedSource()
    finally:
        for p in src.rglob("*"):
            if p.is_file():
                p.chmod(0o644)


def test_straight_alpha_resize_does_not_blacken_transparent_rgb(tmp_path: Path) -> None:
    """Regression test for glTF opaque RGBA textures (e.g. piano): RGB=(255,255,255), A=0 must stay white."""
    arr = np.zeros((1024, 1024, 4), dtype=np.uint8)
    arr[:, :, :3] = 255  # pure white RGB everywhere
    arr[:, :, 3] = 0
    arr[:32, :32, 3] = 255  # sparse alpha island
    tex = tmp_path / "panel.png"
    Image.fromarray(arr, mode="RGBA").save(tex)

    out_p, _stat = oa.optimize_texture_file(tex, role="albedo", max_res=256)
    assert out_p.suffix == ".png"
    with Image.open(out_p) as im:
        assert im.size == (256, 256)
        assert im.mode == "RGBA"
        out_arr = np.asarray(im)
        # Straight RGB MUST remain white (not zeroed by premultiplied alpha!)
        assert float(out_arr[:, :, :3].mean()) > 250.0


# =============================================================================
# Full-Library Projection (--project-savings) Test
# =============================================================================


def test_project_library_savings_respects_safety_gate_and_heavy_cohort(tmp_path: Path) -> None:
    manifest = {
        "release": 174,
        "files": {
            "Assets/Object/RoboDojo/Rigid/block/00000/object.usdz": ["a", 130_000_000],
            "Assets/Object/RoboDojo/Rigid/towel/00000/object.usd": ["b", 2_000_000],
            "Assets/Object/RoboDojo/Rigid/towel/00000/textures/albedo.png": ["c", 40_000_000],
            "Assets/Object/RoboDojo/Dynamic/conveyor/00000/object.usdz": ["d", 550_000_000],
            "Assets/Object/RoboDojo/Deformable/cloth/00000/object.usd": ["e", 25_000_000],
            "Assets/Object/RoboDojo/Rigid/small_cup/00000/object.usdz": ["f", 2_000_000],
            "Assets/Room/scene1/scene.usd": ["g", 900_000_000],  # ignored (not Assets/Object)
        },
    }
    gz_path = tmp_path / "174.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(manifest, fh)

    proj = oa.project_library_savings(gz_path, heavy_threshold_mb=20.0)
    assert proj["release"] == 174
    assert proj["all_objects"]["count"] == 5
    assert proj["heavy_objects"]["count"] == 4
    # Deformable & Dynamic MUST have 0 Tier 2 savings
    assert proj["by_kind"]["Deformable"]["tier2_saved_gb"] == 0.0
    assert proj["by_kind"]["Dynamic"]["tier2_saved_gb"] == 0.0
    assert proj["by_kind"]["Rigid"]["tier1_saved_gb"] > 0.0
    assert proj["by_kind"]["Rigid"]["tier2_saved_gb"] > 0.0
    assert proj["all_objects"]["projected_gb"] < proj["all_objects"]["orig_gb"]

    # CLI smoke test
    out_json = tmp_path / "proj.json"
    rc = oa.main(["--project-savings", str(gz_path), "--json-out", str(out_json)])
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["all_objects"]["count"] == 5


def test_fast_png_kwargs_and_batch_fault_tolerance(tmp_path: Path) -> None:
    """Verify --fast-png selects compress_level=4 for >2048px PNGs and batch skips bad items cleanly."""
    assert oa._png_save_kwargs(1024, 1024, 4096, 4096, fast_png=True) == {
        "format": "PNG",
        "optimize": False,
        "compress_level": 4,
    }
    assert oa._png_save_kwargs(2048, 2048, 2048, 2048, fast_png=True) == {
        "format": "PNG",
        "optimize": False,
        "compress_level": 4,
    }
    assert oa._png_save_kwargs(512, 512, 512, 512, fast_png=True) == {
        "format": "PNG",
        "optimize": True,
        "compress_level": 6,
    }
    assert oa._png_save_kwargs(2048, 2048, 4096, 4096, fast_png=False) == {
        "format": "PNG",
        "optimize": True,
        "compress_level": 6,
    }

    in_root = tmp_path / "in"
    good = _write_simple_unpacked_asset(
        in_root / "Assets" / "Object" / "RoboDojo" / "Rigid" / "cup" / "00000",
        size_m=[0.15, 0.15, 0.15],
        with_unbound_mat=False,
        with_unused_file=False,
        tex_res=128,
    )
    bad = in_root / "Assets" / "Object" / "RoboDojo" / "Rigid" / "broken" / "00000"
    bad.mkdir(parents=True)  # empty dir -> FileNotFoundError, must NOT abort batch

    list_file = tmp_path / "batch_list.txt"
    list_file.write_text(
        "Assets/Object/RoboDojo/Rigid/cup/00000\nAssets/Object/RoboDojo/Rigid/broken/00000\n",
        encoding="utf-8",
    )
    out_root = tmp_path / "out"
    out_json = tmp_path / "batch_report.json"

    rc = oa.main(
        [
            "--json-out",
            str(out_json),
            "batch",
            "--inputs-file",
            str(list_file),
            "--in-root",
            str(in_root),
            "--out-root",
            str(out_root),
            "--fast-png",
            "--no-tier2",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["summary"]["total"] == 2
    assert rep["summary"]["succeeded"] == 1
    assert rep["summary"]["failed"] == 1
    assert rep["summary"]["unresolved_dep_failures"] == 0
    assert (out_root / "Assets" / "Object" / "RoboDojo" / "Rigid" / "cup" / "00000" / "object.usd").is_file()
    assert len(rep["errors"]) == 1
    assert str(good) in rep["items"][0]["input_dir"]


def test_tier2_preserves_custom_uv_primvar_name_and_shader_normal_role(tmp_path: Path) -> None:
    """Regression test for assets like bicycle/00000 using primvar `uv` and shader name `tex_normal`."""
    src = tmp_path / "in" / "Rigid" / "bike_like" / "00000"
    src.mkdir(parents=True)
    tex_dir = src / "textures"
    tex_dir.mkdir()
    # Generic filename `extracted_image_2.png` wired via shader prim `tex_normal` -> MUST stay PNG normal
    norm_arr = np.full((256, 256, 3), [128, 128, 255], dtype=np.uint8)
    Image.fromarray(norm_arr, mode="RGB").save(tex_dir / "extracted_image_2.png")

    verts, tris, uvs = _make_sphere_mesh(n_lat=40, n_lon=40, radius=0.15)
    stage = Usd.Stage.CreateNew(str(src / "object.usd"))
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/root/visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v.tolist()) for v in verts]))
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr(tris.reshape(-1).tolist())
    # Custom UV primvar name `uv` (not `st`)
    uv_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("uv", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv_pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uvs]))

    mat = UsdShade.Material.Define(stage, "/root/Looks/M")
    sh = UsdShade.Shader.Define(stage, "/root/Looks/M/Pbr")
    sh.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    nt = UsdShade.Shader.Define(stage, "/root/Looks/M/tex_normal")
    nt.CreateIdAttr("UsdUVTexture")
    nt.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/extracted_image_2.png"))
    sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
        nt.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    (src / "metadata.json").write_text(json.dumps({"physics": {"size": [0.3, 0.3, 0.3]}}), encoding="utf-8")

    out = tmp_path / "out" / "Rigid" / "bike_like" / "00000"
    rep = oa.optimize_asset_dir(
        src,
        out,
        oa.OptimizeConfig(
            tier1=True,
            tier2=True,
            force_tier2=True,
            tier2_min_tris=500,
            target_tris=1200,
            max_hausdorff_ratio=0.05,
            max_p99_ratio=0.03,
        ),
    )
    assert rep.tier2_applied is True
    assert rep.unresolved_local_deps == []
    # Generic filename wired through `tex_normal` MUST stay PNG (not JPEG!)
    assert (out / "textures" / "extracted_image_2.png").is_file()
    assert not (out / "textures" / "extracted_image_2.jpg").exists()

    # Decimated mesh MUST preserve primvar `uv` with updated faceVarying count (NOT stale vertex array or renamed `st`)
    st_out = Usd.Stage.Open(str(out / "object.usd"))
    m_out = UsdGeom.Mesh(st_out.GetPrimAtPath("/root/visual"))
    n_f = len(m_out.GetFaceVertexCountsAttr().Get())
    pv_api = UsdGeom.PrimvarsAPI(m_out)
    uv_out = pv_api.GetPrimvar("uv")
    assert uv_out and uv_out.HasValue()
    assert uv_out.GetInterpolation() == UsdGeom.Tokens.faceVarying
    assert len(uv_out.Get()) == n_f * 3
    assert not pv_api.HasPrimvar("st")


def _make_multi_island_grid_mesh(
    nx: int = 36, ny: int = 36, patch_cells: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a planar 3D mesh whose UVs are split into many discontinuous islands across [0, 1]^2.

    Models single-mesh, no-subset micro-island UV atlases (like `RoboDojo/Rigid/bicycle/00000`)
    where aggressive decimation bridges triangles across distinct UV islands.
    """
    xs = np.linspace(0.0, 0.3, nx + 1, dtype=np.float32)
    ys = np.linspace(0.0, 0.3, ny + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([gx.reshape(-1), gy.reshape(-1), np.zeros((nx + 1) * (ny + 1), dtype=np.float32)], axis=1)

    tris: list[list[int]] = []
    uv_fv: list[list[list[float]]] = []
    stride = ny + 1
    for i in range(nx):
        for j in range(ny):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = i * stride + (j + 1)
            d = (i + 1) * stride + (j + 1)
            # Deterministic checkerboard jump between far-apart UV islands
            island_id = ((i // patch_cells) * 7 + (j // patch_cells) * 13) % 4
            ox, oy = [(0.05, 0.05), (0.85, 0.05), (0.05, 0.85), (0.85, 0.85)][island_id]
            du = 0.01 / patch_cells
            u0 = ox + (i % patch_cells) * du
            v0 = oy + (j % patch_cells) * du
            u1 = u0 + du
            v1 = v0 + du
            tris.append([a, b, d])
            uv_fv.append([[u0, v0], [u1, v0], [u1, v1]])
            tris.append([a, d, c])
            uv_fv.append([[u0, v0], [u1, v1], [u0, v1]])
    return verts, np.asarray(tris, dtype=np.int32), np.asarray(uv_fv, dtype=np.float32)


def test_tier2_uv_seam_protection_rolls_back_multi_island_mesh_to_tier1(tmp_path: Path) -> None:
    """Verify cross-UV-island decimation is detected and safely rolled back to Tier 1 (zero color bleed)."""
    verts, tris, uv_fv = _make_multi_island_grid_mesh(nx=36, ny=36, patch_cells=2)
    assert len(tris) == 36 * 36 * 2

    # Direct unit test on compute_uv_seam_stretch:
    # 1) Legitimate planar coarsening inside a single continuous UV chart -> low stretch
    v_single = verts.copy()
    uv_single_o = np.stack([v_single[tris, 0] / 0.3, v_single[tris, 1] / 0.3], axis=-1).astype(np.float32)
    v_coarse = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.3, 0.0], [0.0, 0.3, 0.0]], dtype=np.float32)
    f_coarse = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uv_coarse = np.stack([v_coarse[f_coarse, 0] / 0.3, v_coarse[f_coarse, 1] / 0.3], axis=-1).astype(np.float32)
    st_clean = oa.compute_uv_seam_stretch(v_single, tris, uv_single_o, v_coarse, f_coarse, uv_coarse)
    assert st_clean["delta_area_frac"] == 0.0
    assert st_clean["uv_area_ratio"] == pytest.approx(1.0, abs=0.05)

    # 2) Cross-island jump on coarse triangles -> massive stretch detected
    uv_bad = np.array(
        [[[0.05, 0.05], [0.85, 0.05], [0.85, 0.85]], [[0.05, 0.05], [0.85, 0.85], [0.05, 0.85]]],
        dtype=np.float32,
    )
    st_bad = oa.compute_uv_seam_stretch(verts, tris, uv_fv, v_coarse, f_coarse, uv_bad)
    assert st_bad["delta_area_frac"] > 0.9
    assert st_bad["uv_area_ratio"] > 10.0

    # End-to-end test: multi-island single mesh with textured material MUST roll back to Tier 1
    src = tmp_path / "in" / "Rigid" / "multi_island_bike" / "00000"
    src.mkdir(parents=True)
    tex_dir = src / "textures"
    tex_dir.mkdir()
    _make_noise_rgb(1536, 1536, seed=7).save(tex_dir / "atlas_albedo.png")

    stage = Usd.Stage.CreateNew(str(src / "object.usd"))
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/root/visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v.tolist()) for v in verts]))
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr(tris.reshape(-1).tolist())
    uv_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "uv", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    uv_pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uv_fv.reshape(-1, 2)]))

    mat = UsdShade.Material.Define(stage, "/root/Looks/AtlasMat")
    sh = UsdShade.Shader.Define(stage, "/root/Looks/AtlasMat/Pbr")
    sh.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    at = UsdShade.Shader.Define(stage, "/root/Looks/AtlasMat/AlbedoTex")
    at.CreateIdAttr("UsdUVTexture")
    at.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/atlas_albedo.png"))
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        at.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    (src / "metadata.json").write_text(json.dumps({"physics": {"size": [0.3, 0.3, 0.05]}}), encoding="utf-8")

    out = tmp_path / "out" / "Rigid" / "multi_island_bike" / "00000"
    rep = oa.optimize_asset_dir(
        src,
        out,
        oa.OptimizeConfig(
            tier1=True,
            tier2=True,
            force_tier2=True,
            tier2_min_tris=500,
            target_tris=200,
            max_hausdorff_ratio=0.05,
            max_p99_ratio=0.03,
        ),
    )
    # Tier 1 texture compression still succeeded (1536 PNG -> 1024 JPG)
    assert rep.tier1_applied is True
    assert rep.unresolved_local_deps == []
    assert (out / "textures" / "atlas_albedo.jpg").is_file()
    assert rep.opt_bytes < rep.orig_bytes
    # Tier 2 safely rolled back due to cross-UV-island stretch, preserving original mesh & UVs verbatim
    assert rep.tier2_applied is False
    assert rep.opt_visual_tris == rep.orig_visual_tris
    assert any(m.status == "rolled_back_uv_seam" for m in rep.meshes)
    rolled = [m for m in rep.meshes if m.status == "rolled_back_uv_seam"][0]
    assert rolled.uv_seam_area_frac is not None and rolled.uv_seam_area_frac > 0.08
    assert rolled.uv_area_ratio is not None and rolled.uv_area_ratio > 5.0
