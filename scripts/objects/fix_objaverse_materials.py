#!/usr/bin/env python3
"""Audit and repair MolmoSpaces Objaverse (`obja_*`) USD materials and textures for Isaac Sim 5.1 RTX.

Root causes addressed:
  1. **Category A — Async `UsdPreviewSurface` -> MDL JIT race in Isaac Sim 5.1 RTX (recoverable)**:
     MolmoSpaces Objaverse `.usda` files converted by AI2-THOR's MJCF-USD converter author only a
     `UsdPreviewSurface` + `UsdUVTexture` + `UsdPrimvarReader_float2` graph with:
       - no native `OmniPBR.mdl` (`outputs:mdl:surface`) binding, forcing Hydra/MaterialDB to
         asynchronously translate and JIT-compile a bespoke MDL module for every object;
       - a spurious `outputs:displacement.connect` to an empty `PreviewSurface.outputs:displacement`;
       - non-standard `string inputs:varname = "st"` (instead of `token`) and `sourceColorSpace = "auto"`;
       - `delete apiSchemas = ["PhysxRigidBodyAPI", "PhysxArticulationAPI"]` on Material/Shader prims.
     In multi-object scenes or batched `check_object.py` runs (where RTX async material/texture loads
     are active), uncompiled/unstreamed `UsdPreviewSurface` materials evaluate diffuse albedo to
     `(0, 0, 0)` (glossy black with white specular highlight) even when the disk PNG is vividly colored.
     Binding Isaac Sim's shared precompiled `OmniPBR.mdl` on `outputs:mdl:surface` alongside the
     cleaned `UsdPreviewSurface` on `outputs:surface` eliminates per-object MDL JIT stalls and
     restores immediate, accurate color rendering while keeping non-MDL USD viewers compatible.

  2. **Category B — Corrupted all-black `[0, 0, 0]` upstream PNG textures (unrecoverable from texture)**:
     A subset of upstream MolmoSpaces Objaverse assets ship a 3,142-byte identically all-zero `[0, 0, 0]`
     1024x1024 PNG (e.g. `obja_headphones/00003`, `obja_apple/00000`, `obja_banana/00023`). These cannot
     be recovered by USD material fixes and are classified for quarantine / re-captioning / upstream re-bake.

Usage:
    # Pure-CPU texture audit of an asset tree (no pxr required)
    python scripts/objects/fix_objaverse_materials.py audit --root /path/to/assets --out audit.json

    # Repair existing obja_* object.usd files into an output staging tree (needs pxr / ofw-sim python)
    ofw-sim python scripts/objects/fix_objaverse_materials.py fix \\
        --root /path/to/in_root --out-dir /path/to/out_root --summary fix_summary.json

    # In-place repair of selected IDs
    ofw-sim python scripts/objects/fix_objaverse_materials.py fix \\
        --root /path/to/assets_root --ids Rigid/obja_banana/00000 Rigid/obja_alarm_clock/00035
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usd_import_common as common  # noqa: E402

SCRIPT = "scripts/objects/fix_objaverse_materials.py"
VERSION = 1

TEXTURE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tga", ".webp"})
ALL_BLACK_MAX_RGB_THRESHOLD = 2
NEAR_BLACK_P99_RGB_THRESHOLD = 15
PREVIEW_BLACK_MAX_MEAN = 85.0
PREVIEW_BLACK_MAX_CHROMA = 8.0
TEXTURE_COLORFUL_MIN_CHROMA = 20.0
TEXTURE_BRIGHT_MIN_P95 = 60.0


def srgb_to_linear(channel_01: float) -> float:
    """Convert an sRGB channel in [0, 1] to linear light."""
    c = min(max(float(channel_01), 0.0), 1.0)
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def mean_linear_color(mean_rgb_255: list[float] | tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert an 8-bit sRGB mean triplet `[R, G, B]` into linear RGB `[0, 1]` for `diffuse_color_constant`."""
    return (
        round(srgb_to_linear(float(mean_rgb_255[0]) / 255.0), 5),
        round(srgb_to_linear(float(mean_rgb_255[1]) / 255.0), 5),
        round(srgb_to_linear(float(mean_rgb_255[2]) / 255.0), 5),
    )


def inspect_texture_image(
    img_path: Path,
    *,
    black_max_threshold: int = ALL_BLACK_MAX_RGB_THRESHOLD,
    near_black_p99_threshold: int = NEAR_BLACK_P99_RGB_THRESHOLD,
) -> dict[str, Any]:
    """Compute RGB brightness/chroma statistics for a texture image and detect all-black source PNGs."""
    img_path = Path(img_path)
    with Image.open(img_path) as im:
        mode = im.mode
        w, h = im.size
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    max_rgb = [int(rgb[..., c].max()) for c in range(3)]
    min_rgb = [int(rgb[..., c].min()) for c in range(3)]
    # Subsample large textures for fast percentile computation while keeping exact min/max above.
    step = 4 if max(w, h) >= 512 else 1
    sub = rgb[::step, ::step].astype(np.float32)
    mean_rgb = [round(float(sub[..., c].mean()), 2) for c in range(3)]
    p50_rgb = [round(float(np.percentile(sub[..., c], 50)), 2) for c in range(3)]
    p95_rgb = [round(float(np.percentile(sub[..., c], 95)), 2) for c in range(3)]
    p99_rgb = [round(float(np.percentile(sub[..., c], 99)), 2) for c in range(3)]
    chroma = sub.max(axis=-1) - sub.min(axis=-1)
    p95_chroma = round(float(np.percentile(chroma, 95)), 2)
    max_ch = sub.max(axis=-1)
    frac_zero = round(float((max_ch == 0).mean()), 4)
    return {
        "name": img_path.name,
        "mode": mode,
        "size": [int(w), int(h)],
        "bytes": int(img_path.stat().st_size),
        "mean_rgb": mean_rgb,
        "p50_rgb": p50_rgb,
        "p95_rgb": p95_rgb,
        "p99_rgb": p99_rgb,
        "max_rgb": max_rgb,
        "min_rgb": min_rgb,
        "p95_chroma": p95_chroma,
        "frac_zero": frac_zero,
        "is_all_black": max(max_rgb) <= black_max_threshold,
        "is_near_black": max(p99_rgb) <= near_black_p99_threshold,
    }


def inspect_object_textures(obj_dir: Path) -> list[dict[str, Any]]:
    """Inspect all texture images under `obj_dir/textures/` (or `obj_dir/Textures/`)."""
    obj_dir = Path(obj_dir)
    out: list[dict[str, Any]] = []
    for sub in ("textures", "Textures"):
        tex_dir = obj_dir / sub
        if not tex_dir.is_dir():
            continue
        for tp in sorted(tex_dir.iterdir()):
            if tp.is_file() and tp.suffix.lower() in TEXTURE_EXTS:
                out.append(inspect_texture_image(tp))
    return out


def is_preview_rendered_black(preview_stats: dict[str, Any] | None) -> bool:
    """Return True if a rendered preview image (`sim.png`) appears jet-black / achromatic dark gray."""
    if not preview_stats:
        return False
    mean_rgb = preview_stats.get("mean_rgb")
    if not mean_rgb or len(mean_rgb) < 3:
        return False
    p90_chroma = float(preview_stats.get("p90_chroma", 0.0))
    return max(float(v) for v in mean_rgb[:3]) <= PREVIEW_BLACK_MAX_MEAN and p90_chroma <= PREVIEW_BLACK_MAX_CHROMA


def classify_object_textures(
    tex_stats: list[dict[str, Any]],
    *,
    preview_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify an `obja_*` object into Category A (recoverable USD upgrade) vs Category B (all-black source PNG).

    Returns a dict with:
      - `category`: one of:
          * `"B_all_black_source_texture"`: all disk textures have `max(RGB) <= 2` (unrecoverable from texture).
          * `"B_near_black_source_texture"`: all disk textures have `p99(RGB) <= 15` (genuinely near-black texture).
          * `"missing_texture"`: no texture files on disk.
          * `"A_recoverable_usd_material"`: valid disk texture; safe/recommended for `OmniPBR.mdl` USD upgrade.
      - `recoverable`: bool (True only for Category A).
      - `preview_rendered_black`: bool | None (True when valid texture rendered jet-black in preview).
      - `has_colorful_texture`: bool (True when texture has vibrant chroma or bright luminance).
    """
    if not tex_stats:
        return {
            "category": "missing_texture",
            "recoverable": False,
            "preview_rendered_black": is_preview_rendered_black(preview_stats) if preview_stats else None,
            "has_colorful_texture": False,
        }

    all_black = all(bool(t.get("is_all_black")) for t in tex_stats)
    if all_black:
        return {
            "category": "B_all_black_source_texture",
            "recoverable": False,
            "preview_rendered_black": is_preview_rendered_black(preview_stats) if preview_stats else None,
            "has_colorful_texture": False,
        }

    near_black = all(bool(t.get("is_near_black")) for t in tex_stats)
    if near_black:
        return {
            "category": "B_near_black_source_texture",
            "recoverable": False,
            "preview_rendered_black": is_preview_rendered_black(preview_stats) if preview_stats else None,
            "has_colorful_texture": False,
        }

    has_colorful = any(
        float(t.get("p95_chroma", 0.0)) >= TEXTURE_COLORFUL_MIN_CHROMA
        or max(float(v) for v in (t.get("p95_rgb") or [0.0, 0.0, 0.0])) >= TEXTURE_BRIGHT_MIN_P95
        for t in tex_stats
    )
    prev_black = is_preview_rendered_black(preview_stats) if preview_stats is not None else None
    return {
        "category": "A_recoverable_usd_material",
        "recoverable": True,
        "preview_rendered_black": prev_black,
        "has_colorful_texture": has_colorful,
    }


def _strip_deleted_api_schemas(layer, prim_path, Sdf_mod) -> bool:
    """Remove `delete apiSchemas` entries from a prim spec while keeping explicit/prepended/appended items."""
    spec = layer.GetPrimAtPath(prim_path)
    if not spec or not spec.HasInfo("apiSchemas"):
        return False
    op = spec.GetInfo("apiSchemas")
    deleted = getattr(op, "deletedItems", None)
    if not deleted:
        return False
    if getattr(op, "isExplicit", False):
        spec.SetInfo("apiSchemas", Sdf_mod.TokenListOp.CreateExplicit(list(op.explicitItems)))
    elif getattr(op, "prependedItems", None) or getattr(op, "appendedItems", None):
        spec.SetInfo(
            "apiSchemas",
            Sdf_mod.TokenListOp.Create(
                prependedItems=list(op.prependedItems),
                appendedItems=list(op.appendedItems),
            ),
        )
    else:
        spec.ClearInfo("apiSchemas")
    return True


def _resolve_texture_mean_linear(
    tex_rel_path: str,
    asset_dir: Path | None,
) -> tuple[float, float, float]:
    """Compute a linear RGB fallback color from `tex_rel_path` if readable, else neutral `(0.5, 0.5, 0.5)`."""
    if asset_dir is not None and tex_rel_path:
        cand = (asset_dir / tex_rel_path).resolve()
        if cand.is_file():
            try:
                stats = inspect_texture_image(cand)
                return mean_linear_color(stats["mean_rgb"])
            except Exception:
                pass
    return (0.5, 0.5, 0.5)


def upgrade_stage_materials(
    stage,
    root=None,
    *,
    asset_dir: Path | None = None,
    Gf_mod=None,
    Sdf_mod=None,
    Usd_mod=None,
    UsdGeom_mod=None,
    UsdShade_mod=None,
) -> dict[str, int]:
    """Upgrade `UsdPreviewSurface` materials on `stage` with shared `OmniPBR.mdl` + USD cleanup (idempotent).

    For each `UsdShade.Material` under `root` (or the full stage):
      1. Strips `delete apiSchemas` list-op noise from `Scope`/`Material`/`Shader` prims and empty
         `material:binding:physics = None` relationships from meshes.
      2. Removes unused `outputs:displacement` on `Material` and `UsdPreviewSurface` (prevents extra
         displacement MDL JIT compile in Hydra/RTX).
      3. Normalizes `UsdPrimvarReader_float2.inputs:varname` from `string` -> `token` (`"st"`).
      4. Sets explicit `sourceColorSpace = "sRGB"` and attribute `colorSpace = "sRGB"` on diffuse `UsdUVTexture`.
      5. Authors a native `OmniPBR.mdl` shader bound to `outputs:mdl:surface` (while preserving the cleaned
         `UsdPreviewSurface` on `outputs:surface` for non-MDL USD viewers).
    """
    if any(m is None for m in (Gf_mod, Sdf_mod, Usd_mod, UsdGeom_mod, UsdShade_mod)):
        _Gf, _Sdf, _Usd, _UsdGeom, _, _UsdShade, _ = common.pxr_modules()
        Gf_mod = Gf_mod or _Gf
        Sdf_mod = Sdf_mod or _Sdf
        Usd_mod = Usd_mod or _Usd
        UsdGeom_mod = UsdGeom_mod or _UsdGeom
        UsdShade_mod = UsdShade_mod or _UsdShade

    layer = stage.GetEditTarget().GetLayer()
    prims = list(Usd_mod.PrimRange(root)) if root is not None else list(stage.Traverse())

    materials_upgraded = 0
    displacement_removed = 0
    varnames_fixed = 0
    deleted_schemas_cleaned = 0
    empty_phys_bindings_removed = 0

    for prim in prims:
        ptype = prim.GetTypeName()
        if ptype in ("Scope", "Material", "Shader"):
            if _strip_deleted_api_schemas(layer, prim.GetPath(), Sdf_mod):
                deleted_schemas_cleaned += 1

        if prim.IsA(UsdGeom_mod.Mesh) and prim.HasRelationship("material:binding:physics"):
            spec = layer.GetPrimAtPath(prim.GetPath())
            if spec and "material:binding:physics" in spec.relationships:
                rel_spec = spec.relationships["material:binding:physics"]
                if not rel_spec.targetPathList.GetAddedOrExplicitItems():
                    prim.RemoveProperty("material:binding:physics")
                    empty_phys_bindings_removed += 1

        if not prim.IsA(UsdShade_mod.Material):
            continue

        mat = UsdShade_mod.Material(prim)
        if prim.HasAttribute("outputs:displacement"):
            prim.RemoveProperty("outputs:displacement")
            displacement_removed += 1

        tex_rel_path: str | None = None
        roughness_val = 0.5
        metallic_val = 0.0
        diffuse_const: tuple[float, float, float] | None = None

        for child in list(prim.GetChildren()):
            if not child.IsA(UsdShade_mod.Shader):
                continue
            sh = UsdShade_mod.Shader(child)
            sid = sh.GetIdAttr().Get() if sh.GetIdAttr() else None
            if sid == "UsdPreviewSurface":
                r_inp = sh.GetInput("roughness")
                if r_inp and r_inp.Get() is not None:
                    roughness_val = float(r_inp.Get())
                m_inp = sh.GetInput("metallic")
                if m_inp and m_inp.Get() is not None:
                    metallic_val = float(m_inp.Get())
                d_inp = sh.GetInput("diffuseColor")
                if d_inp and not d_inp.HasConnectedSource() and d_inp.Get() is not None:
                    dv = d_inp.Get()
                    diffuse_const = (float(dv[0]), float(dv[1]), float(dv[2]))
                if child.HasAttribute("outputs:displacement"):
                    child.RemoveProperty("outputs:displacement")
            elif sid == "UsdUVTexture":
                f_inp = sh.GetInput("file")
                ap = f_inp.Get() if f_inp else None
                if ap is not None and getattr(ap, "path", ""):
                    tex_rel_path = ap.path
                sh.CreateInput("sourceColorSpace", Sdf_mod.ValueTypeNames.Token).Set("sRGB")
                if f_inp and f_inp.GetAttr() and hasattr(f_inp.GetAttr(), "SetColorSpace"):
                    f_inp.GetAttr().SetColorSpace("sRGB")
            elif sid == "UsdPrimvarReader_float2":
                v_inp = sh.GetInput("varname")
                v_val = str(v_inp.Get()) if (v_inp and v_inp.Get()) else "st"
                v_type = str(v_inp.GetTypeName()) if v_inp else ""
                if v_type != "token":
                    child.RemoveProperty("inputs:varname")
                    sh.CreateInput("varname", Sdf_mod.ValueTypeNames.Token).Set(v_val)
                    varnames_fixed += 1

        # Author/update shared precompiled OmniPBR.mdl shader on outputs:mdl:surface.
        if tex_rel_path or diffuse_const is not None:
            mdl_path = prim.GetPath().AppendChild("OmniPBR")
            mdl = UsdShade_mod.Shader.Define(stage, mdl_path)
            mdl.CreateImplementationSourceAttr(UsdShade_mod.Tokens.sourceAsset)
            mdl.SetSourceAsset(Sdf_mod.AssetPath("OmniPBR.mdl"), "mdl")
            mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
            if tex_rel_path:
                dt = mdl.CreateInput("diffuse_texture", Sdf_mod.ValueTypeNames.Asset)
                dt.Set(Sdf_mod.AssetPath(tex_rel_path))
                if dt.GetAttr() and hasattr(dt.GetAttr(), "SetColorSpace"):
                    dt.GetAttr().SetColorSpace("sRGB")
                fallback_rgb = _resolve_texture_mean_linear(tex_rel_path, asset_dir)
                mdl.CreateInput("diffuse_tint", Sdf_mod.ValueTypeNames.Color3f).Set(Gf_mod.Vec3f(1.0, 1.0, 1.0))
                mdl.CreateInput("diffuse_color_constant", Sdf_mod.ValueTypeNames.Color3f).Set(
                    Gf_mod.Vec3f(*fallback_rgb)
                )
            else:
                assert diffuse_const is not None
                mdl.CreateInput("diffuse_color_constant", Sdf_mod.ValueTypeNames.Color3f).Set(
                    Gf_mod.Vec3f(*diffuse_const)
                )
            mdl.CreateInput("reflection_roughness_constant", Sdf_mod.ValueTypeNames.Float).Set(float(roughness_val))
            mdl.CreateInput("metallic_constant", Sdf_mod.ValueTypeNames.Float).Set(float(metallic_val))
            mat.CreateSurfaceOutput("mdl").ConnectToSource(mdl.ConnectableAPI(), "out")
            materials_upgraded += 1

    return {
        "materials_upgraded": materials_upgraded,
        "displacement_removed": displacement_removed,
        "varnames_fixed": varnames_fixed,
        "deleted_schemas_cleaned": deleted_schemas_cleaned,
        "empty_phys_bindings_removed": empty_phys_bindings_removed,
    }


def _copy_asset_siblings(src_dir: Path, dst_dir: Path) -> None:
    """Copy/hardlink non-USD sibling files (`textures/`, `metadata.json`, `description.json`) to `dst_dir`."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if item.name == "object.usd":
            continue
        dst = dst_dir / item.name
        if item.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            for child in sorted(item.rglob("*")):
                if not child.is_file():
                    continue
                rel = child.relative_to(src_dir)
                cdst = dst_dir / rel
                cdst.parent.mkdir(parents=True, exist_ok=True)
                if cdst.exists():
                    continue
                try:
                    os.link(child, cdst)
                except OSError:
                    shutil.copy2(child, cdst)
        elif item.is_file() and not dst.exists():
            try:
                os.link(item, dst)
            except OSError:
                shutil.copy2(item, dst)


def fix_object_dir(
    src_obj_dir: Path,
    *,
    dst_obj_dir: Path | None = None,
    usd_format: str = "usdc",
    dry_run: bool = False,
    skip_all_black_source: bool = True,
    pxr_mods=None,
) -> dict[str, Any]:
    """Audit and repair one `obja_*` object directory (`object.usd` + sibling `textures/`)."""
    src_obj_dir = Path(src_obj_dir).resolve()
    usd_in = src_obj_dir / "object.usd"
    if not usd_in.is_file():
        return {"status": "skipped", "reason": "missing_object_usd", "src_dir": str(src_obj_dir)}

    tex_stats = inspect_object_textures(src_obj_dir)
    cls = classify_object_textures(tex_stats)
    if skip_all_black_source and cls["category"] == "B_all_black_source_texture":
        return {
            "status": "quarantined_all_black_source",
            "classification": cls,
            "textures": tex_stats,
            "src_dir": str(src_obj_dir),
        }

    if dry_run:
        return {
            "status": "dry_run_would_fix",
            "classification": cls,
            "textures": tex_stats,
            "src_dir": str(src_obj_dir),
        }

    if pxr_mods is None:
        pxr_mods = common.pxr_modules()
    Gf, Sdf, Usd, UsdGeom, _, UsdShade, UsdUtils = pxr_mods

    out_dir = Path(dst_obj_dir).resolve() if dst_obj_dir is not None else src_obj_dir
    if out_dir != src_obj_dir:
        _copy_asset_siblings(src_obj_dir, out_dir)

    stage = Usd.Stage.Open(str(usd_in))
    if not stage:
        raise RuntimeError(f"Failed to open USD stage: {usd_in}")
    root = stage.GetDefaultPrim()
    stats = upgrade_stage_materials(
        stage,
        root,
        asset_dir=src_obj_dir,
        Gf_mod=Gf,
        Sdf_mod=Sdf,
        Usd_mod=Usd,
        UsdGeom_mod=UsdGeom,
        UsdShade_mod=UsdShade,
    )

    usd_out = out_dir / "object.usd"
    tmp_out = out_dir / f".object.{os.getpid()}.tmp.usd"
    try:
        stage.GetRootLayer().Export(str(tmp_out), args={"format": usd_format})
        os.replace(tmp_out, usd_out)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise

    _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd_out)))
    if unresolved:
        raise ValueError(f"unresolved asset dependencies after fix in {usd_out}: {list(unresolved)}")

    return {
        "status": "fixed",
        "classification": cls,
        "textures": tex_stats,
        "usd_stats": stats,
        "out_usd": str(usd_out),
        "sha256": common.sha256_file(usd_out),
    }


def discover_objaverse_dirs(root: Path, ids: list[str] | None = None) -> list[tuple[str, Path]]:
    """Discover `Rigid/obja_<cat>/<idx>` directories under `root` (supports both repo root and `Rigid/` root)."""
    root = Path(root)
    rigid_base = root / "Assets/Object/RoboDojo/Rigid"
    if not rigid_base.is_dir():
        rigid_base = root / "Rigid" if (root / "Rigid").is_dir() else root

    if ids:
        out: list[tuple[str, Path]] = []
        for raw in ids:
            clean = raw.strip().strip("/")
            if clean.startswith("Assets/Object/RoboDojo/"):
                clean = clean[len("Assets/Object/RoboDojo/") :]
            if clean.startswith("Rigid/"):
                rel = clean[len("Rigid/") :]
                oid = clean
            else:
                rel = clean
                oid = f"Rigid/{clean}"
            cand = rigid_base / rel
            out.append((oid, cand))
        return out

    found: list[tuple[str, Path]] = []
    if not rigid_base.is_dir():
        return found
    for cat_dir in sorted(rigid_base.iterdir()):
        if not cat_dir.is_dir() or not cat_dir.name.startswith("obja_"):
            continue
        for idx_dir in sorted(cat_dir.iterdir()):
            if idx_dir.is_dir():
                found.append((f"Rigid/{cat_dir.name}/{idx_dir.name}", idx_dir))
    return found


def batch_audit(root: Path, *, ids: list[str] | None = None) -> dict[str, Any]:
    """Pure-CPU texture audit across all `obja_*` objects under `root`."""
    pairs = discover_objaverse_dirs(root, ids=ids)
    counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for oid, d in pairs:
        tex_stats = inspect_object_textures(d)
        cls = classify_object_textures(tex_stats)
        counts[cls["category"]] += 1
        rows.append(
            {
                "oid": oid,
                "usd_exists": (d / "object.usd").is_file(),
                "category": cls["category"],
                "recoverable": cls["recoverable"],
                "has_colorful_texture": cls["has_colorful_texture"],
                "textures": tex_stats,
            }
        )
    return {
        "script": SCRIPT,
        "version": VERSION,
        "root": str(root),
        "total": len(rows),
        "counts": dict(sorted(counts.items())),
        "all_black_source_ids": [r["oid"] for r in rows if r["category"] == "B_all_black_source_texture"],
        "near_black_source_ids": [r["oid"] for r in rows if r["category"] == "B_near_black_source_texture"],
        "recoverable_ids": [r["oid"] for r in rows if r["category"] == "A_recoverable_usd_material"],
        "objects": rows,
    }


def batch_fix(
    in_root: Path,
    *,
    out_root: Path | None = None,
    ids: list[str] | None = None,
    usd_format: str = "usdc",
    dry_run: bool = False,
    skip_all_black_source: bool = True,
    pxr_mods=None,
) -> dict[str, Any]:
    """Batch-repair `obja_*` `object.usd` files under `in_root` (in-place or into `out_root`)."""
    pairs = discover_objaverse_dirs(in_root, ids=ids)
    if not dry_run and pxr_mods is None:
        pxr_mods = common.pxr_modules()

    fixed: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for oid, src_dir in pairs:
        dst_dir = (Path(out_root) / "Assets/Object/RoboDojo" / oid) if out_root is not None else None
        try:
            res = fix_object_dir(
                src_dir,
                dst_obj_dir=dst_dir,
                usd_format=usd_format,
                dry_run=dry_run,
                skip_all_black_source=skip_all_black_source,
                pxr_mods=pxr_mods,
            )
            res["oid"] = oid
            st = res["status"]
            if st in ("fixed", "dry_run_would_fix"):
                fixed.append(res)
            elif st == "quarantined_all_black_source":
                quarantined.append(res)
            else:
                skipped.append(res)
        except Exception as exc:
            failed.append({"oid": oid, "src_dir": str(src_dir), "error": f"{type(exc).__name__}: {exc}"})

    return {
        "script": SCRIPT,
        "version": VERSION,
        "in_root": str(in_root),
        "out_root": str(out_root) if out_root is not None else str(in_root),
        "dry_run": dry_run,
        "summary": {
            "total": len(pairs),
            "fixed": len(fixed),
            "quarantined_all_black_source": len(quarantined),
            "skipped": len(skipped),
            "failed": len(failed),
        },
        "fixed": fixed,
        "quarantined": quarantined,
        "skipped": skipped,
        "failed": failed,
    }


def _load_ids(ids: list[str] | None, ids_file: Path | None) -> list[str] | None:
    out: list[str] = list(ids or [])
    if ids_file is not None:
        for ln in Path(ids_file).read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return list(dict.fromkeys(out)) if out else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Pure-CPU texture audit of obja_* assets.")
    p_audit.add_argument("--root", type=Path, required=True, help="Asset root directory")
    p_audit.add_argument("--ids", nargs="*", default=None)
    p_audit.add_argument("--ids-file", type=Path, default=None)
    p_audit.add_argument("--out", type=Path, required=True, help="Output JSON report path")

    p_fix = sub.add_parser("fix", help="Upgrade obja_* object.usd materials with OmniPBR.mdl + USD cleanup.")
    p_fix.add_argument("--root", type=Path, required=True, help="Input asset root directory")
    p_fix.add_argument("--out-dir", type=Path, default=None, help="Output asset root (default: modify in-place)")
    p_fix.add_argument("--ids", nargs="*", default=None)
    p_fix.add_argument("--ids-file", type=Path, default=None)
    p_fix.add_argument("--usd-format", choices=("usdc", "usda"), default="usdc")
    p_fix.add_argument("--dry-run", action="store_true")
    p_fix.add_argument(
        "--include-all-black",
        action="store_true",
        help="Also upgrade USD materials on objects whose source PNG is all-black [0,0,0] (default: quarantine/skip)",
    )
    p_fix.add_argument("--summary", type=Path, default=None, help="Optional summary JSON output path")

    args = parser.parse_args(argv)
    ids = _load_ids(args.ids, args.ids_file)

    if args.command == "audit":
        rep = batch_audit(args.root, ids=ids)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[obja-fix] audit total={rep['total']} counts={json.dumps(rep['counts'])} -> {args.out}", flush=True)
        return 0

    rep = batch_fix(
        args.root,
        out_root=args.out_dir,
        ids=ids,
        usd_format=args.usd_format,
        dry_run=args.dry_run,
        skip_all_black_source=not args.include_all_black,
    )
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[obja-fix] fix summary={json.dumps(rep['summary'])}", flush=True)
    return 1 if rep["failed"] else 0


if __name__ == "__main__":
    code = main()
    if getattr(common, "APP", None) is not None:
        if code:
            os._exit(code)
        common.APP.close()
    raise SystemExit(code)
