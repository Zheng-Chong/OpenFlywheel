"""Pure-CPU unit tests for `scripts/objects/fix_objaverse_materials.py`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fix_objaverse_materials as obja_fix  # noqa: E402


def _write_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_srgb_to_linear_and_mean_linear_color():
    assert obja_fix.srgb_to_linear(0.0) == 0.0
    assert obja_fix.srgb_to_linear(1.0) == 1.0
    assert obja_fix.srgb_to_linear(0.02) == pytest.approx(0.02 / 12.92, rel=1e-5)
    assert obja_fix.srgb_to_linear(0.5) == pytest.approx(((0.5 + 0.055) / 1.055) ** 2.4, rel=1e-5)
    lin = obja_fix.mean_linear_color([255.0, 0.0, 128.0])
    assert lin[0] == 1.0
    assert lin[1] == 0.0
    assert 0.20 < lin[2] < 0.23


def test_inspect_texture_image_bright_vs_all_black_vs_near_black(tmp_path: Path):
    yellow_p = _write_png(tmp_path / "yellow.png", (180, 155, 10))
    black_p = _write_png(tmp_path / "black.png", (0, 0, 0))
    near_p = _write_png(tmp_path / "near.png", (8, 8, 8))

    st_y = obja_fix.inspect_texture_image(yellow_p)
    assert st_y["is_all_black"] is False
    assert st_y["is_near_black"] is False
    assert st_y["mean_rgb"] == [180.0, 155.0, 10.0]
    assert st_y["p95_chroma"] == 170.0

    st_b = obja_fix.inspect_texture_image(black_p)
    assert st_b["is_all_black"] is True
    assert st_b["is_near_black"] is True
    assert st_b["max_rgb"] == [0, 0, 0]

    st_n = obja_fix.inspect_texture_image(near_p)
    assert st_n["is_all_black"] is False
    assert st_n["is_near_black"] is True
    assert st_n["max_rgb"] == [8, 8, 8]


def test_classify_object_textures_categories(tmp_path: Path):
    yellow = obja_fix.inspect_texture_image(_write_png(tmp_path / "y.png", (180, 150, 8)))
    black = obja_fix.inspect_texture_image(_write_png(tmp_path / "b.png", (0, 0, 0)))
    near = obja_fix.inspect_texture_image(_write_png(tmp_path / "n.png", (8, 8, 8)))

    cls_a = obja_fix.classify_object_textures(
        [yellow],
        preview_stats={"mean_rgb": [46.7, 46.6, 46.7], "p90_chroma": 1.0},
    )
    assert cls_a["category"] == "A_recoverable_usd_material"
    assert cls_a["recoverable"] is True
    assert cls_a["has_colorful_texture"] is True
    assert cls_a["preview_rendered_black"] is True

    cls_a_ok = obja_fix.classify_object_textures(
        [yellow],
        preview_stats={"mean_rgb": [217.0, 208.0, 76.0], "p90_chroma": 200.0},
    )
    assert cls_a_ok["category"] == "A_recoverable_usd_material"
    assert cls_a_ok["preview_rendered_black"] is False

    cls_b1 = obja_fix.classify_object_textures([black])
    assert cls_b1["category"] == "B_all_black_source_texture"
    assert cls_b1["recoverable"] is False

    cls_b2 = obja_fix.classify_object_textures([near])
    assert cls_b2["category"] == "B_near_black_source_texture"
    assert cls_b2["recoverable"] is False

    cls_m = obja_fix.classify_object_textures([])
    assert cls_m["category"] == "missing_texture"
    assert cls_m["recoverable"] is False


def test_discover_and_batch_audit(tmp_path: Path):
    base = tmp_path / "Assets/Object/RoboDojo/Rigid"
    # Category A: bright banana
    b_dir = base / "obja_banana/00000"
    b_dir.mkdir(parents=True)
    (b_dir / "object.usd").write_text("#usda 1.0\n", encoding="utf-8")
    _write_png(b_dir / "textures/banana.png", (190, 165, 12))

    # Category B1: all-black headphones
    h_dir = base / "obja_headphones/00003"
    h_dir.mkdir(parents=True)
    (h_dir / "object.usd").write_text("#usda 1.0\n", encoding="utf-8")
    _write_png(h_dir / "textures/hp.png", (0, 0, 0))

    # Non-obja folder should be ignored
    other = base / "mug/00000"
    other.mkdir(parents=True)
    _write_png(other / "textures/mug.png", (0, 0, 0))

    rep = obja_fix.batch_audit(tmp_path)
    assert rep["total"] == 2
    assert rep["recoverable_ids"] == ["Rigid/obja_banana/00000"]
    assert rep["all_black_source_ids"] == ["Rigid/obja_headphones/00003"]
    assert rep["counts"] == {"A_recoverable_usd_material": 1, "B_all_black_source_texture": 1}

    # Dry-run batch_fix respects quarantine & id filter
    dry = obja_fix.batch_fix(tmp_path, dry_run=True)
    assert dry["summary"]["fixed"] == 1
    assert dry["summary"]["quarantined_all_black_source"] == 1
    assert dry["fixed"][0]["oid"] == "Rigid/obja_banana/00000"
    assert dry["quarantined"][0]["oid"] == "Rigid/obja_headphones/00003"


# ---------------------------------------------------------------------------
# Minimal in-memory fake USD/pxr harness to verify upgrade_stage_materials()
# cleanly on pure-CPU hosts without usd-core / Isaac Sim installed.
# ---------------------------------------------------------------------------


class _FakePath(str):
    def AppendChild(self, name: str) -> _FakePath:
        return _FakePath(f"{self}/{name}")


class _FakeAssetPath:
    def __init__(self, path: str):
        self.path = path


class _FakeTokenListOp:
    def __init__(self, *, explicitItems=(), prependedItems=(), appendedItems=(), deletedItems=(), isExplicit=False):
        self.explicitItems = list(explicitItems)
        self.prependedItems = list(prependedItems)
        self.appendedItems = list(appendedItems)
        self.deletedItems = list(deletedItems)
        self.isExplicit = isExplicit

    @classmethod
    def Create(cls, *, prependedItems=(), appendedItems=(), deletedItems=()):
        return cls(prependedItems=prependedItems, appendedItems=appendedItems, deletedItems=deletedItems)

    @classmethod
    def CreateExplicit(cls, items=()):
        return cls(explicitItems=items, isExplicit=True)


class _FakeAttr:
    def __init__(self, name: str, type_name: str, val=None, connected: bool = False):
        self.name = name
        self.type_name = type_name
        self.val = val
        self.connected = connected
        self.color_space = ""
        self.source = None

    def Get(self):
        return self.val

    def Set(self, v):
        self.val = v

    def GetTypeName(self):
        return self.type_name

    def GetAttr(self):
        return self

    def HasConnectedSource(self):
        return self.connected

    def SetColorSpace(self, cs: str):
        self.color_space = cs

    def ConnectToSource(self, api, out_name: str):
        self.source = (api.prim.path, out_name)


class _FakeRelSpec:
    def __init__(self, items):
        self.targetPathList = SimpleNamespace(GetAddedOrExplicitItems=lambda: list(items))


class _FakePrimSpec:
    def __init__(self, api_schemas=None, relationships=None):
        self._info = {}
        if api_schemas is not None:
            self._info["apiSchemas"] = api_schemas
        self.relationships = dict(relationships or {})

    def HasInfo(self, key: str) -> bool:
        return key in self._info

    def GetInfo(self, key: str):
        return self._info[key]

    def SetInfo(self, key: str, val):
        self._info[key] = val

    def ClearInfo(self, key: str):
        self._info.pop(key, None)


class _FakePrim:
    def __init__(self, path: str, type_name: str, *, children=None, attrs=None, rels=None):
        self.path = _FakePath(path)
        self.type_name = type_name
        self.children = list(children or [])
        self.attrs: dict[str, _FakeAttr] = dict(attrs or {})
        self.rels: set[str] = set(rels or [])
        self.mdl_asset = None
        self.mdl_sub = None
        self.impl_src = None

    def GetPath(self):
        return self.path

    def GetTypeName(self):
        return self.type_name

    def GetChildren(self):
        return list(self.children)

    def IsA(self, cls_tag) -> bool:
        return self.type_name == cls_tag

    def HasAttribute(self, name: str) -> bool:
        return name in self.attrs

    def HasRelationship(self, name: str) -> bool:
        return name in self.rels

    def RemoveProperty(self, name: str):
        self.attrs.pop(name, None)
        self.rels.discard(name)


class _FakeShader:
    def __init__(self, prim: _FakePrim):
        self.prim = prim

    def GetIdAttr(self):
        return self.prim.attrs.get("info:id")

    def GetInput(self, name: str):
        return self.prim.attrs.get(f"inputs:{name}")

    def CreateInput(self, name: str, type_name: str):
        key = f"inputs:{name}"
        if key not in self.prim.attrs:
            self.prim.attrs[key] = _FakeAttr(key, type_name)
        return self.prim.attrs[key]

    def CreateImplementationSourceAttr(self, src):
        self.prim.impl_src = src

    def SetSourceAsset(self, ap, ctx):
        self.prim.mdl_asset = (ap.path, ctx)

    def SetSourceAssetSubIdentifier(self, sub, ctx):
        self.prim.mdl_sub = (sub, ctx)

    def ConnectableAPI(self):
        return self

    @classmethod
    def Define(cls, stage, path: _FakePath):
        parent_path = str(path).rsplit("/", 1)[0]
        parent = stage.by_path[parent_path]
        existing = stage.by_path.get(str(path))
        if existing is None:
            existing = _FakePrim(str(path), "Shader")
            parent.children.append(existing)
            stage.by_path[str(path)] = existing
        return cls(existing)


class _FakeMaterial:
    def __init__(self, prim: _FakePrim):
        self.prim = prim

    def CreateSurfaceOutput(self, render_context: str = ""):
        key = f"outputs:{render_context}:surface" if render_context else "outputs:surface"
        if key not in self.prim.attrs:
            self.prim.attrs[key] = _FakeAttr(key, "token")
        return self.prim.attrs[key]


class _FakeStage:
    def __init__(self, prims: list[_FakePrim], specs: dict[str, _FakePrimSpec]):
        self._prims = prims
        self.by_path = {str(p.path): p for p in prims}
        self._layer = SimpleNamespace(GetPrimAtPath=lambda p: specs.get(str(p)))

    def GetEditTarget(self):
        return SimpleNamespace(GetLayer=lambda: self._layer)

    def Traverse(self):
        return list(self._prims)


def test_upgrade_stage_materials_binds_omnipbr_and_is_idempotent(tmp_path: Path):
    _write_png(tmp_path / "textures/banana.png", (180, 150, 10))

    pv_reader = _FakePrim(
        "/root/Materials/mat/Primvar_st_float2",
        "Shader",
        attrs={
            "info:id": _FakeAttr("info:id", "token", "UsdPrimvarReader_float2"),
            "inputs:varname": _FakeAttr("inputs:varname", "string", "st"),
        },
    )
    uv_tex = _FakePrim(
        "/root/Materials/mat/DiffuseTexture",
        "Shader",
        attrs={
            "info:id": _FakeAttr("info:id", "token", "UsdUVTexture"),
            "inputs:file": _FakeAttr("inputs:file", "asset", _FakeAssetPath("./textures/banana.png")),
            "inputs:sourceColorSpace": _FakeAttr("inputs:sourceColorSpace", "token", "auto"),
        },
    )
    preview = _FakePrim(
        "/root/Materials/mat/PreviewSurface",
        "Shader",
        attrs={
            "info:id": _FakeAttr("info:id", "token", "UsdPreviewSurface"),
            "inputs:diffuseColor": _FakeAttr("inputs:diffuseColor", "color3f", None, connected=True),
            "inputs:roughness": _FakeAttr("inputs:roughness", "float", 0.42),
            "inputs:metallic": _FakeAttr("inputs:metallic", "float", 0.0),
            "outputs:displacement": _FakeAttr("outputs:displacement", "token"),
        },
    )
    mat = _FakePrim(
        "/root/Materials/mat",
        "Material",
        children=[preview, uv_tex, pv_reader],
        attrs={"outputs:displacement": _FakeAttr("outputs:displacement", "token")},
    )
    mesh = _FakePrim("/root/body/visual", "Mesh", rels={"material:binding:physics"})
    specs = {
        "/root/Materials/mat": _FakePrimSpec(
            api_schemas=_FakeTokenListOp.Create(deletedItems=["PhysxRigidBodyAPI", "PhysxArticulationAPI"])
        ),
        "/root/body/visual": _FakePrimSpec(relationships={"material:binding:physics": _FakeRelSpec([])}),
    }
    stage = _FakeStage([mat, preview, uv_tex, pv_reader, mesh], specs)

    Gf_mod = SimpleNamespace(Vec3f=lambda x, y, z: (x, y, z))
    Sdf_mod = SimpleNamespace(
        AssetPath=_FakeAssetPath,
        TokenListOp=_FakeTokenListOp,
        ValueTypeNames=SimpleNamespace(Token="token", Asset="asset", Color3f="color3f", Float="float"),
    )
    Usd_mod = SimpleNamespace(PrimRange=lambda root: stage.Traverse())
    UsdGeom_mod = SimpleNamespace(Mesh="Mesh")
    UsdShade_mod = SimpleNamespace(
        Material=type("M", (), {"__new__": lambda cls, p: _FakeMaterial(p)}),
        Shader=type("S", (), {"__new__": lambda cls, p: _FakeShader(p), "Define": _FakeShader.Define}),
        Tokens=SimpleNamespace(sourceAsset="sourceAsset"),
    )
    # Match prim.IsA checks against sentinel strings
    UsdShade_mod.Material = _FakeMaterial
    UsdShade_mod.Shader = _FakeShader
    mat.IsA = lambda tag: tag is _FakeMaterial
    for sh_p in (preview, uv_tex, pv_reader):
        sh_p.IsA = lambda tag, p=sh_p: tag is _FakeShader
    mesh.IsA = lambda tag: tag == "Mesh"

    res1 = obja_fix.upgrade_stage_materials(
        stage,
        asset_dir=tmp_path,
        Gf_mod=Gf_mod,
        Sdf_mod=Sdf_mod,
        Usd_mod=Usd_mod,
        UsdGeom_mod=UsdGeom_mod,
        UsdShade_mod=UsdShade_mod,
    )
    assert res1 == {
        "materials_upgraded": 1,
        "displacement_removed": 1,
        "varnames_fixed": 1,
        "deleted_schemas_cleaned": 1,
        "empty_phys_bindings_removed": 1,
    }
    assert "outputs:displacement" not in mat.attrs
    assert "outputs:displacement" not in preview.attrs
    assert pv_reader.attrs["inputs:varname"].type_name == "token"
    assert pv_reader.attrs["inputs:varname"].val == "st"
    assert uv_tex.attrs["inputs:sourceColorSpace"].val == "sRGB"
    assert uv_tex.attrs["inputs:file"].color_space == "sRGB"
    assert not specs["/root/Materials/mat"].HasInfo("apiSchemas")
    assert "material:binding:physics" not in mesh.rels

    mdl_prim = stage.by_path["/root/Materials/mat/OmniPBR"]
    assert mdl_prim.mdl_asset == ("OmniPBR.mdl", "mdl")
    assert mdl_prim.mdl_sub == ("OmniPBR", "mdl")
    assert mdl_prim.attrs["inputs:diffuse_texture"].val.path == "./textures/banana.png"
    assert mdl_prim.attrs["inputs:diffuse_texture"].color_space == "sRGB"
    assert mdl_prim.attrs["inputs:diffuse_tint"].val == (1.0, 1.0, 1.0)
    assert mdl_prim.attrs["inputs:reflection_roughness_constant"].val == pytest.approx(0.42)
    assert mat.attrs["outputs:mdl:surface"].source == ("/root/Materials/mat/OmniPBR", "out")
    # Fallback color reflects yellow linear RGB (R > G >> B)
    fb = mdl_prim.attrs["inputs:diffuse_color_constant"].val
    assert fb[0] > fb[1] > 0.25 and fb[2] < 0.01

    # Second pass is cleanly idempotent (no duplicate OmniPBR prims, 0 extra cleanups)
    mdl_prim.IsA = lambda tag: tag is _FakeShader
    res2 = obja_fix.upgrade_stage_materials(
        stage,
        asset_dir=tmp_path,
        Gf_mod=Gf_mod,
        Sdf_mod=Sdf_mod,
        Usd_mod=Usd_mod,
        UsdGeom_mod=UsdGeom_mod,
        UsdShade_mod=UsdShade_mod,
    )
    assert res2["materials_upgraded"] == 1
    assert res2["displacement_removed"] == 0
    assert res2["varnames_fixed"] == 0
    assert res2["deleted_schemas_cleaned"] == 0
    assert res2["empty_phys_bindings_removed"] == 0


def test_cli_audit_writes_json(tmp_path: Path):
    base = tmp_path / "Assets/Object/RoboDojo/Rigid/obja_banana/00000"
    base.mkdir(parents=True)
    (base / "object.usd").write_text("#usda 1.0\n", encoding="utf-8")
    _write_png(base / "textures/t.png", (200, 180, 10))
    out_json = tmp_path / "out/audit.json"
    rc = obja_fix.main(["audit", "--root", str(tmp_path), "--out", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total"] == 1
    assert data["recoverable_ids"] == ["Rigid/obja_banana/00000"]
