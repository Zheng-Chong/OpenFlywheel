"""Comprehensive unit tests for `scripts/objects/audit_asset_library.py`.

Covers positive (bad asset -> 100% caught) and negative (good asset -> 0 false positives)
cases across all 6 quality gate rule groups, both with OpenUSD (`pxr`) when installed and
in pure-CPU fallback mode (`use_pxr=False` / `--no-pxr`), plus CLI flags.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_asset_library as gate  # noqa: E402

HAS_PXR = gate.pxr_available()


def _save_solid_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _save_preview_with_fg(
    path: Path,
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = (210, 210, 210),
    size: tuple[int, int] = (128, 128),
) -> Path:
    """Create a synthetic studio render with a colored centered object on a uniform floor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), bg_rgb, dtype=np.uint8)
    h0, h1 = size[1] // 4, 3 * size[1] // 4
    w0, w1 = size[0] // 4, 3 * size[0] // 4
    arr[h0:h1, w0:w1] = fg_rgb
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _omnipbr_usda(tex_ref: str = "./textures/albedo.png") -> str:
    return f"""#usda 1.0
(
    defaultPrim = "root"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "root"
{{
    def Scope "Looks"
    {{
        def Material "Mat"
        {{
            token outputs:mdl:surface.connect = </root/Looks/Mat/OmniPBR.outputs:out>
            token outputs:surface.connect = </root/Looks/Mat/Preview.outputs:surface>

            def Shader "OmniPBR"
            {{
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                asset inputs:diffuse_texture = @{tex_ref}@
                token outputs:out
            }}

            def Shader "Preview"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </root/Looks/Mat/Tex.outputs:rgb>
                token outputs:surface
            }}

            def Shader "Tex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{tex_ref}@
                float3 outputs:rgb
            }}
        }}
    }}
}}
"""


def _preview_only_usda(tex_ref: str = "./textures/albedo.png") -> str:
    return f"""#usda 1.0
(
    defaultPrim = "root"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "root"
{{
    def Scope "Looks"
    {{
        def Material "Mat"
        {{
            token outputs:surface.connect = </root/Looks/Mat/Preview.outputs:surface>

            def Shader "Preview"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </root/Looks/Mat/Tex.outputs:rgb>
                token outputs:surface
            }}

            def Shader "Tex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{tex_ref}@
                float3 outputs:rgb
            }}
        }}
    }}
}}
"""


def _valid_names(
    *,
    cat_en: str = "cup",
    cat_zh: str = "杯子",
    en: list[str] | None = None,
    zh: list[str] | None = None,
) -> dict:
    return {
        "category": {"en": cat_en, "zh": cat_zh},
        "en": en or ["red cup", "ceramic red cup", "glossy red ceramic cup with curved handle"],
        "zh": zh or ["红杯子", "陶瓷红杯子", "带弧形手柄的亮面红色陶瓷杯子"],
    }


def _make_clean_object(
    root: Path,
    oid: str = "Rigid/demo_cup/00000",
    *,
    namespace: str = "Real2Sim",
    size: list[float] | None = None,
    tex_rgb: tuple[int, int, int] = (200, 45, 45),
    preview_fg_rgb: tuple[int, int, int] | None = (200, 45, 45),
    names: dict | None = None,
    caption_color: list[str] | None = None,
    description_lines: list[str] | None = None,
    runtime_ready: bool | None = True,
    use_omnipbr: bool = True,
) -> Path:
    obj_dir = root / "Assets" / "Object" / namespace / oid
    obj_dir.mkdir(parents=True, exist_ok=True)
    _save_solid_png(obj_dir / "textures" / "albedo.png", tex_rgb)
    usd_text = _omnipbr_usda("./textures/albedo.png") if use_omnipbr else _preview_only_usda("./textures/albedo.png")
    (obj_dir / "object.usda").write_text(usd_text, encoding="utf-8")

    meta: dict = {
        "uuid": "11111111-2222-3333-4444-555555555555",
        "physics": {"mass": 0.25, "size": size if size is not None else [0.08, 0.08, 0.11]},
        "has_textures": True,
    }
    if runtime_ready is not None:
        meta["runtime_ready"] = runtime_ready
    (obj_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    resolved_names = names if names is not None else _valid_names()
    desc = {
        "uuid": meta["uuid"],
        "caption": {
            "name": [resolved_names["en"][0]],
            "color": caption_color if caption_color is not None else ["red"],
        },
        "description": description_lines if description_lines is not None else ["A glossy red ceramic cup."],
        "names": resolved_names,
    }
    (obj_dir / "description.json").write_text(json.dumps(desc, indent=2, ensure_ascii=False), encoding="utf-8")

    if preview_fg_rgb is not None:
        _save_preview_with_fg(obj_dir / "preview" / "sim.png", preview_fg_rgb)
    return obj_dir


def _issue_codes(res: dict, severity: str | None = None) -> set[str]:
    return {iss["code"] for iss in res["issues"] if severity is None or iss["severity"] == severity}


# =============================================================================
# Clean Baseline (0 Errors, 0 Warnings — zero false positives)
# =============================================================================


@pytest.mark.parametrize("use_pxr", [False, True] if HAS_PXR else [False])
def test_clean_object_and_scene_pass_with_zero_issues(tmp_path: Path, use_pxr: bool) -> None:
    obj_dir = _make_clean_object(tmp_path)
    # Valid auxiliary all-zero metallic, emissive & GenieSim 3-letter maps must NOT trigger all_black_texture.
    _save_solid_png(obj_dir / "textures" / "albedo_metallic.png", (0, 0, 0))
    _save_solid_png(obj_dir / "textures" / "mat_emissive.png", (0, 0, 0))
    _save_solid_png(obj_dir / "textures" / "scoop_Rgh.png", (0, 0, 0))
    _save_solid_png(obj_dir / "textures" / "scoop_Met.png", (0, 0, 0))

    # Clean planar cloth deformable (2 positive axes + 1 zero axis is valid!)
    _make_clean_object(
        tmp_path,
        oid="Deformable/flat_cloth/00000",
        size=[0.5, 0.4, 0.0],
        tex_rgb=(60, 120, 210),
        preview_fg_rgb=(60, 120, 210),
        caption_color=["blue"],
        description_lines=["A flat blue cotton cloth."],
        names=_valid_names(
            cat_en="cloth",
            cat_zh="布",
            en=["blue cloth", "cotton blue cloth", "rectangular blue cotton table cloth"],
            zh=["蓝布", "棉质蓝布", "长方形蓝色纯棉桌布"],
        ),
    )

    # Clean scene with valid relative references and solid-color UsdPreviewSurface walls
    scene_dir = tmp_path / "Assets" / "Room" / "clean_room"
    (scene_dir / "usd").mkdir(parents=True)
    (scene_dir / "usd" / "table.usda").write_text(
        '#usda 1.0\ndef Xform "Table"\n{\n    def Shader "S"\n    {\n'
        '        uniform token info:id = "UsdPreviewSurface"\n    }\n}\n',
        encoding="utf-8",
    )
    (scene_dir / "clean_room.usd").write_text(
        '#usda 1.0\ndef Xform "Scene"\n{\n    def "T" (\n        prepend references = @./usd/table.usda@\n    )\n'
        "    {\n    }\n}\n",
        encoding="utf-8",
    )

    report = gate.audit_roots([tmp_path], gate.AuditConfig(check_scenes=True, strict=True, use_pxr=use_pxr))
    assert report["summary"]["total_targets"] == 3
    assert report["summary"]["total_errors"] == 0
    assert report["summary"]["total_warnings"] == 0
    assert report["summary"]["gate_passed"] is True


# =============================================================================
# Rule 1: Dangling Texture & Layer References (ERROR)
# =============================================================================


@pytest.mark.parametrize("use_pxr", [False, True] if HAS_PXR else [False])
def test_rule1_dangling_usda_mdl_and_metadata_textures(tmp_path: Path, use_pxr: bool) -> None:
    obj_dir = _make_clean_object(tmp_path, oid="Deformable/usdcraft_daily_demo/00000")
    # Remove referenced texture -> dangling USD ref + runtime_ready inconsistency!
    (obj_dir / "textures" / "albedo.png").unlink()

    # Add an .mdl file referencing a missing texture and an empty texture_2d("") (empty must be ignored).
    (obj_dir / "mat.mdl").write_text(
        "mdl 1.6;\nusing ::tex import texture_2d;\n"
        'export material M() = let { texture_2d a = texture_2d("./textures/missing_mdl.png"); '
        'texture_2d b = texture_2d(""); } in material();\n',
        encoding="utf-8",
    )
    # Declare missing texture in metadata.json
    meta = json.loads((obj_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["texture_refs"] = ["textures/declared_missing.png"]
    (obj_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    report = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=use_pxr))
    res = report["results"][0]
    err_codes = _issue_codes(res, "ERROR")
    assert "dangling_reference" in err_codes
    assert "dangling_mdl_texture" in err_codes
    assert "dangling_metadata_texture" in err_codes
    assert "missing_declared_textures" in err_codes
    assert "runtime_ready_inconsistent" in err_codes


@pytest.mark.skipif(not HAS_PXR, reason="pxr not installed")
def test_rule1_pxr_catches_dangling_texture_in_binary_usdc_and_usdz(tmp_path: Path) -> None:
    from pxr import Sdf, Usd

    obj_dir = _make_clean_object(tmp_path, oid="Rigid/bin_missing_tex/00000")
    (obj_dir / "object.usda").unlink()
    (obj_dir / "textures" / "albedo.png").unlink()

    # Author a binary .usdc referencing missing ./textures/missing_bin.png
    usdc_path = obj_dir / "object.usdc"
    src_layer = Sdf.Layer.CreateAnonymous("tmp.usda")
    src_layer.ImportFromString(_omnipbr_usda("./textures/missing_bin.png"))
    src_layer.Export(str(usdc_path), args={"format": "usdc"})

    # Also build a .usdz packing a .usda referencing missing textures/inside_missing.png
    inner_usda = obj_dir / "_tmp_inner.usda"
    inner_usda.write_text(_omnipbr_usda("textures/inside_missing.png"), encoding="utf-8")
    usdz_path = obj_dir / "broken.usdz"
    writer_cls = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
    writer = writer_cls.CreateNew(str(usdz_path))
    writer.AddFile(str(inner_usda), "object.usda")
    writer.Save()
    inner_usda.unlink()

    report = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=True))
    res = report["results"][0]
    assert res["pxr_used"] is True
    err_msgs = [iss["message"] for iss in res["issues"] if iss["severity"] == "ERROR"]
    assert any("missing_bin.png" in m for m in err_msgs)
    assert any("inside_missing.png" in m for m in err_msgs)


# =============================================================================
# Rule 2: Hardcoded Absolute Paths (ERROR)
# =============================================================================


@pytest.mark.parametrize("use_pxr", [False, True] if HAS_PXR else [False])
def test_rule2_hardcoded_absolute_paths_blocked(tmp_path: Path, use_pxr: bool) -> None:
    scene_dir = tmp_path / "Assets" / "Room" / "bad_abs_scene"
    scene_dir.mkdir(parents=True)
    (scene_dir / "bad_abs_scene.usd").write_text(
        """#usda 1.0
def Xform "Scene"
{
    def "Bg" ( prepend references = @/data/robodojo-assets/Assets/Room/real_scene3/usd/background.usda@ ) {}
    def "Table" ( prepend references = @/mnt/shared/table.usda@ ) {}
    def "Home" ( prepend references = @/home/alice/lights.usda@ ) {}
    def "Mac" ( prepend references = @/Users/bob/prop.usda@ ) {}
    def "Win" ( prepend references = @C:\\assets\\desk.usd@ ) {}
}
""",
        encoding="utf-8",
    )

    report = gate.audit_roots([tmp_path], gate.AuditConfig(check_scenes=True, use_pxr=use_pxr))
    res = report["results"][0]
    abs_issues = [iss for iss in res["issues"] if iss["code"] == "hardcoded_absolute_path"]
    assert len(abs_issues) == 5
    assert all(iss["severity"] == "ERROR" for iss in abs_issues)


def test_rule2_sibling_scene_staging_warning_vs_library_root_and_complete_mode(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    scene_dir = staging / "Assets" / "Room" / "real_scene3_plus_d32"
    scene_dir.mkdir(parents=True)
    (scene_dir / "real_scene3_plus_d32.usd").write_text(
        '#usda 1.0\ndef Xform "Scene"\n{\n    def "Bg" (\n        prepend references = @../real_scene3/usd/bg.usda@\n'
        "    )\n    {\n    }\n}\n",
        encoding="utf-8",
    )

    # 1. Partial staging without --library-root -> WARNING (0 ERROR)
    r_staging = gate.audit_roots([staging], gate.AuditConfig(check_scenes=True))
    assert r_staging["summary"]["total_errors"] == 0
    assert _issue_codes(r_staging["results"][0], "WARNING") == {"unverified_sibling_scene_ref"}

    # 2. With --require-complete-library -> ERROR
    r_complete = gate.audit_roots([staging], gate.AuditConfig(check_scenes=True, require_complete_library=True))
    assert r_complete["summary"]["total_errors"] == 1
    assert _issue_codes(r_complete["results"][0], "ERROR") == {"dangling_reference"}

    # 3. With --library-root containing real_scene3/usd/bg.usda -> 0 ERROR, 0 WARNING!
    lib = tmp_path / "full_lib"
    (lib / "Assets" / "Room" / "real_scene3" / "usd").mkdir(parents=True)
    (lib / "Assets" / "Room" / "real_scene3" / "usd" / "bg.usda").write_text("#usda 1.0\n", encoding="utf-8")
    r_lib = gate.audit_roots([staging], gate.AuditConfig(check_scenes=True, library_root=lib))
    assert r_lib["summary"]["total_errors"] == 0
    assert r_lib["summary"]["total_warnings"] == 0


# =============================================================================
# Rule 3: All-Black Source Textures (ERROR) & Missing OmniPBR.mdl (WARNING)
# =============================================================================


@pytest.mark.parametrize("use_pxr", [False, True] if HAS_PXR else [False])
def test_rule3_all_black_texture_on_disk_and_in_usdz_and_missing_omnipbr(tmp_path: Path, use_pxr: bool) -> None:
    obj_dir = _make_clean_object(
        tmp_path,
        oid="Rigid/obja_banana/00023",
        tex_rgb=(0, 0, 0),  # Corrupted all-black albedo PNG
        use_omnipbr=False,  # Pure UsdPreviewSurface without OmniPBR.mdl
    )
    # Also pack a second all-black albedo PNG inside a .usdz
    black_inner = _save_solid_png(tmp_path / "tmp_black.png", (0, 0, 0))
    usda_inner = tmp_path / "tmp_inner.usda"
    usda_inner.write_text(_omnipbr_usda("textures/packed_albedo.png"), encoding="utf-8")
    with zipfile.ZipFile(obj_dir / "packed.usdz", "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(usda_inner, "object.usda")
        zf.write(black_inner, "textures/packed_albedo.png")

    report = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=use_pxr))
    res = report["results"][0]
    black_issues = [iss for iss in res["issues"] if iss["code"] == "all_black_texture"]
    assert len(black_issues) == 2
    assert all(iss["severity"] == "ERROR" for iss in black_issues)
    assert "missing_omnipbr_mdl" in _issue_codes(res, "WARNING")
    assert "runtime_ready_inconsistent" in _issue_codes(res, "ERROR")


# =============================================================================
# Rule 4: Preview Render vs Caption Semantic / Color Consistency
# =============================================================================


def test_rule4_rigid_mislabeled_articulated_error_but_articulation_allowed(tmp_path: Path) -> None:
    # Bad: Rigid/* labeled "articulated" / "可动" / "关节"
    _make_clean_object(
        tmp_path,
        oid="Rigid/projectsim_bracket/00000",
        description_lines=["An articulated metal bracket with 可动关节."],
    )
    # Good: Rigid/* explicitly says "non-articulated" / "with no articulated parts" / "不可动"
    _make_clean_object(
        tmp_path,
        oid="Rigid/projectsim_solid_plate/00000",
        description_lines=[
            "A non-articulated solid plate with no articulated parts and without articulated hinges, 不可动无关节."
        ],
        names=_valid_names(
            cat_en="plate",
            cat_zh="板",
            en=["red plate", "metal red plate", "flat red metal mounting plate"],
            zh=["红板", "金属红板", "扁平红色金属安装板"],
        ),
    )
    # Bad: word ending in "no" before "articulated" must STILL be caught (word boundary check)
    _make_clean_object(
        tmp_path,
        oid="Rigid/piano_articulated_lid/00000",
        description_lines=["A miniature piano articulated lid."],
        names=_valid_names(
            cat_en="piano",
            cat_zh="钢琴",
            en=["red piano", "toy red piano", "miniature red wooden toy piano"],
            zh=["红钢琴", "玩具红钢琴", "迷你红色木质玩具钢琴"],
        ),
    )
    # Good: Articulation/* legitimately says "articulated" / "可动"
    _make_clean_object(
        tmp_path,
        oid="Articulation/cabinet/00000",
        description_lines=["An articulated cabinet with 可动门."],
        names=_valid_names(
            cat_en="cabinet",
            cat_zh="柜子",
            en=["red cabinet", "metal red cabinet", "two-door red metal storage cabinet"],
            zh=["红柜子", "金属红柜子", "双门红色金属储物柜"],
        ),
    )

    report = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=False))
    by_id = {r["asset_id"]: r for r in report["results"]}
    assert "rigid_mislabeled_articulated" in _issue_codes(by_id["Rigid/projectsim_bracket/00000"], "ERROR")
    assert "rigid_mislabeled_articulated" in _issue_codes(by_id["Rigid/piano_articulated_lid/00000"], "ERROR")
    assert by_id["Rigid/projectsim_solid_plate/00000"]["error_count"] == 0
    assert by_id["Articulation/cabinet/00000"]["error_count"] == 0


def test_rule4_preview_hsv_color_mismatches_and_thumb_only(tmp_path: Path) -> None:
    # 1. All-black preview render -> ERROR
    d_black = _make_clean_object(tmp_path, oid="Rigid/black_render/00000", preview_fg_rgb=None)
    _save_solid_png(d_black / "preview" / "sim.png", (0, 0, 0), size=(64, 64))

    # 2. Blank uniform preview render -> ERROR
    d_blank = _make_clean_object(
        tmp_path,
        oid="Rigid/blank_render/00000",
        preview_fg_rgb=None,
        names=_valid_names(
            cat_en="mug",
            cat_zh="马克杯",
            en=["red mug", "ceramic red mug", "cylindrical red ceramic coffee mug"],
            zh=["红马克杯", "陶瓷红马克杯", "圆柱形红色陶瓷咖啡马克杯"],
        ),
    )
    _save_solid_png(d_blank / "preview" / "sim.png", (220, 220, 220), size=(64, 64))

    # 3. Jet-black foreground on bright floor (obja black-model bug) while caption says yellow banana -> ERROR
    _make_clean_object(
        tmp_path,
        oid="Rigid/obja_black_banana/00000",
        tex_rgb=(230, 200, 40),
        preview_fg_rgb=(10, 10, 10),
        caption_color=["yellow"],
        description_lines=["A bright yellow banana."],
        names=_valid_names(
            cat_en="banana",
            cat_zh="香蕉",
            en=["yellow banana", "ripe yellow banana", "curved ripe yellow fruit banana"],
            zh=["黄香蕉", "成熟黄香蕉", "弯曲的成熟黄色水果香蕉"],
        ),
    )

    # 4. Achromatic silver/grey saucepan (s95 < 0.08) mislabeled "brown" / "棕色" (robocasa bug) -> WARNING
    _make_clean_object(
        tmp_path,
        oid="Rigid/robocasa_fake_brown/00000",
        tex_rgb=(135, 135, 135),
        preview_fg_rgb=(130, 130, 130),
        caption_color=["brown"],
        description_lines=["A brown stainless steel saucepan."],
        names=_valid_names(
            cat_en="saucepan",
            cat_zh="平底锅",
            en=["brown saucepan", "metal brown saucepan", "long-handle brown metal saucepan"],
            zh=["棕平底锅", "金属棕平底锅", "长柄棕色金属平底锅"],
        ),
    )

    # 5. Good: genuinely black object described as black -> 0 error, 0 warning
    _make_clean_object(
        tmp_path,
        oid="Rigid/true_black_mouse/00000",
        tex_rgb=(35, 35, 35),
        preview_fg_rgb=(12, 12, 12),
        caption_color=["black"],
        description_lines=["A matte black wireless mouse."],
        names=_valid_names(
            cat_en="mouse",
            cat_zh="鼠标",
            en=["black mouse", "wireless black mouse", "matte black ergonomic wireless mouse"],
            zh=["黑鼠标", "无线黑鼠标", "哑光黑色人体工学无线鼠标"],
        ),
    )

    # 6. Only thumbnail.png without preview/sim.png -> WARNING: upstream_thumb_only
    d_thumb = _make_clean_object(
        tmp_path,
        oid="Rigid/thumb_only/00000",
        preview_fg_rgb=None,
        names=_valid_names(
            cat_en="bowl",
            cat_zh="碗",
            en=["red bowl", "ceramic red bowl", "shallow red ceramic soup bowl"],
            zh=["红碗", "陶瓷红碗", "浅口红色陶瓷汤碗"],
        ),
    )
    _save_solid_png(d_thumb / "thumbnail.png", (190, 50, 50))

    report = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=False))
    by_id = {r["asset_id"]: r for r in report["results"]}
    assert "preview_render_black" in _issue_codes(by_id["Rigid/black_render/00000"], "ERROR")
    assert "preview_render_blank" in _issue_codes(by_id["Rigid/blank_render/00000"], "ERROR")
    assert "preview_black_vs_caption_mismatch" in _issue_codes(by_id["Rigid/obja_black_banana/00000"], "ERROR")
    assert "preview_achromatic_vs_chromatic_caption" in _issue_codes(
        by_id["Rigid/robocasa_fake_brown/00000"], "WARNING"
    )
    assert by_id["Rigid/true_black_mouse/00000"]["error_count"] == 0
    assert by_id["Rigid/true_black_mouse/00000"]["warning_count"] == 0
    assert "upstream_thumb_only" in _issue_codes(by_id["Rigid/thumb_only/00000"], "WARNING")


# =============================================================================
# Rule 5: Metadata Integrity & Bilingual Naming Conventions
# =============================================================================


def test_rule5_metadata_json_size_runtime_ready_and_object_names(tmp_path: Path) -> None:
    # 1. Missing metadata.json and invalid JSON description.json
    d_broken = tmp_path / "Assets" / "Object" / "Real2Sim" / "Rigid" / "broken_meta" / "00000"
    d_broken.mkdir(parents=True)
    (d_broken / "object.usda").write_text('#usda 1.0\ndef Xform "root" {}\n', encoding="utf-8")
    (d_broken / "description.json").write_text("{not valid json", encoding="utf-8")

    # 2. Invalid 1-axis physics.size + runtime_ready=true + bad bilingual names ("a red cup." violates BAD)
    d_bad = _make_clean_object(
        tmp_path,
        oid="Rigid/bad_size_and_names/00000",
        size=[0.2, 0.0, 0.0],
        runtime_ready=True,
        names={
            "category": {"en": "cup", "zh": "杯子"},
            "en": ["a red cup.", "cup", "red"],
            "zh": ["一个红杯子。", "杯子", "红"],
        },
    )
    (d_bad / "check.json").write_text(json.dumps({"ok": False}), encoding="utf-8")

    # 3. Explicit runtime_ready=false -> WARNING (not ERROR) when size/textures ok
    _make_clean_object(
        tmp_path,
        oid="Rigid/not_ready_yet/00000",
        runtime_ready=False,
        names=_valid_names(
            cat_en="bottle",
            cat_zh="瓶子",
            en=["red bottle", "plastic red bottle", "tall red plastic sports water bottle"],
            zh=["红瓶子", "塑料红瓶子", "高身红色塑料运动水瓶"],
        ),
    )

    report = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=False))
    by_id = {r["asset_id"]: r for r in report["results"]}

    assert _issue_codes(by_id["Rigid/broken_meta/00000"], "ERROR") == {
        "missing_metadata_json",
        "invalid_description_json",
    }
    bad_errs = _issue_codes(by_id["Rigid/bad_size_and_names/00000"], "ERROR")
    assert "invalid_physics_size" in bad_errs
    assert "runtime_ready_inconsistent" in bad_errs
    assert "invalid_bilingual_names" in bad_errs

    assert by_id["Rigid/not_ready_yet/00000"]["error_count"] == 0
    assert _issue_codes(by_id["Rigid/not_ready_yet/00000"], "WARNING") == {"runtime_ready_false"}


# =============================================================================
# Rule 6: Size Budget, Oversized Texture Resolution & Unreferenced USDZ Waste
# =============================================================================


@pytest.mark.parametrize("use_pxr", [False, True] if HAS_PXR else [False])
def test_rule6_oversized_object_texture_resolution_and_unreferenced_usdz(tmp_path: Path, use_pxr: bool) -> None:
    obj_dir = _make_clean_object(tmp_path, oid="Rigid/bloated_asset/00000")
    # Oversized disk texture (300x300 vs max_tex_res=128)
    _save_solid_png(obj_dir / "textures" / "albedo.png", (180, 60, 60), size=(300, 300))

    # Build a USDZ with one referenced texture and one UNREFERENCED redundant texture
    used_png = _save_solid_png(tmp_path / "used.png", (180, 60, 60), size=(64, 64))
    unused_png = _save_solid_png(tmp_path / "unused_waste.png", (90, 140, 190), size=(64, 64))
    inner_usda = tmp_path / "inner.usda"
    inner_usda.write_text(_omnipbr_usda("textures/used.png"), encoding="utf-8")
    with zipfile.ZipFile(obj_dir / "object.usdz", "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(inner_usda, "object.usda")
        zf.write(used_png, "textures/used.png")
        zf.write(unused_png, "textures/unused_waste.png")

    # Add dummy payload so size exceeds max_mb=0.05
    (obj_dir / "extra.bin").write_bytes(b"X" * 80_000)

    cfg = gate.AuditConfig(max_mb=0.05, max_tex_res=128, use_pxr=use_pxr)
    report = gate.audit_roots([tmp_path], cfg)
    res = report["results"][0]
    assert res["error_count"] == 0
    warn_codes = _issue_codes(res, "WARNING")
    assert "oversized_object" in warn_codes
    assert "oversized_texture_resolution" in warn_codes
    assert "unreferenced_usdz_texture" in warn_codes
    for iss in res["issues"]:
        if iss["rule"] == "rule6_size_and_waste":
            assert "optimize_assets.py" in (iss.get("hint") or "")


# =============================================================================
# CLI Flags: --json, --out, --strict, --check-scenes, --preview-root
# =============================================================================


def test_cli_flags_json_out_strict_and_preview_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    obj_dir = _make_clean_object(tmp_path, oid="Rigid/cli_cup/00000", preview_fg_rgb=None, use_omnipbr=False)
    # Put preview in separate --preview-root directory
    preview_root = tmp_path / "previews"
    _save_preview_with_fg(preview_root / "Rigid/cli_cup/00000" / "preview" / "sim.png", (200, 45, 45))

    out_json = tmp_path / "out" / "report.json"
    # Without --strict: warning-only (missing_omnipbr_mdl) exits 0
    rc = gate.main(
        [
            str(tmp_path),
            "--json",
            "--out",
            str(out_json),
            "--preview-root",
            str(preview_root),
            "--no-pxr",
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_payload["summary"] == file_payload["summary"]
    assert stdout_payload["summary"]["total_errors"] == 0
    assert stdout_payload["summary"]["total_warnings"] == 1
    assert stdout_payload["results"][0]["stats"]["preview"]["classified_color"] == "red"

    # With --strict: warning causes exit 1
    rc_strict = gate.main([str(obj_dir), "--strict", "--preview-root", str(preview_root), "--no-pxr"])
    assert rc_strict == 1


def test_patch_only_mode_skips_untouched_metadata_and_description_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. description.json-only patch overlay (no metadata.json)
    desc_only = tmp_path / "Assets" / "Object" / "RoboDojo" / "Rigid" / "desc_patch_cup" / "00000"
    desc_only.mkdir(parents=True)
    desc_payload = {
        "uuid": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "caption": {"name": ["red cup"], "color": ["red"]},
        "description": ["A rigid red ceramic cup with no articulated parts."],
        "names": _valid_names(),
    }
    (desc_only / "description.json").write_text(json.dumps(desc_payload), encoding="utf-8")

    # 2. metadata.json + textures/ patch overlay (no description.json)
    meta_only = tmp_path / "Assets" / "Object" / "RoboDojo" / "Rigid" / "meta_patch_box" / "00000"
    meta_only.mkdir(parents=True)
    _save_solid_png(meta_only / "textures" / "albedo.png", (120, 160, 200))
    meta_payload = {
        "uuid": "bbbbbbbb-cccc-dddd-eeee-ffffffffffff",
        "physics": {"mass": 0.3, "size": [0.1, 0.1, 0.1]},
        "has_textures": True,
        "runtime_ready": True,
    }
    (meta_only / "metadata.json").write_text(json.dumps(meta_payload), encoding="utf-8")

    # Default mode: reports missing_metadata_json / missing_description_json
    r_full = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=False))
    by_id_full = {r["asset_id"]: r for r in r_full["results"]}
    assert "missing_metadata_json" in _issue_codes(by_id_full["Rigid/desc_patch_cup/00000"], "ERROR")
    assert "missing_description_json" in _issue_codes(by_id_full["Rigid/meta_patch_box/00000"], "ERROR")

    # --patch-only via CLI: 0 ERROR, 0 WARNING, exit code 0!
    rc = gate.main([str(tmp_path), "--patch-only", "--strict", "--json", "--no-pxr"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["patch_only"] is True
    assert payload["summary"]["total_targets"] == 2
    assert payload["summary"]["total_errors"] == 0
    assert payload["summary"]["total_warnings"] == 0

    # Real defects inside the patch files MUST still be caught under --patch-only!
    _save_solid_png(meta_only / "textures" / "albedo.png", (0, 0, 0))
    bad_desc = json.loads((desc_only / "description.json").read_text(encoding="utf-8"))
    bad_desc["description"] = ["An articulated red cup."]
    (desc_only / "description.json").write_text(json.dumps(bad_desc), encoding="utf-8")

    r_bad = gate.audit_roots([tmp_path], gate.AuditConfig(use_pxr=False, patch_only=True))
    by_id_bad = {r["asset_id"]: r for r in r_bad["results"]}
    assert "rigid_mislabeled_articulated" in _issue_codes(by_id_bad["Rigid/desc_patch_cup/00000"], "ERROR")
    assert "all_black_texture" in _issue_codes(by_id_bad["Rigid/meta_patch_box/00000"], "ERROR")
    assert "missing_metadata_json" not in _issue_codes(by_id_bad["Rigid/desc_patch_cup/00000"], "ERROR")
    assert "missing_description_json" not in _issue_codes(by_id_bad["Rigid/meta_patch_box/00000"], "ERROR")
