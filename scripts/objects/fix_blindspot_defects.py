#!/usr/bin/env python3
"""Targeted surgical repair tool for blindspot defects uncovered in the asset library.

Repairs three verified classes of high-severity USD defects without touching `metadata.json`
or `description.json` (producing clean incremental `submit_staging/` overlays that pass
`scripts/objects/audit_asset_library.py --patch-only`):

  1. Zero-mesh ghost shells caused by hardcoded absolute paths or cross-tree `../../../../sources/`
     references (`popcorn_bucket`, `popcorn_scoop`, `projectsim_hw_toolbox_yellow`, `rfw_scissors`,
     `rfw_frying_pan`, `rfw_parcel_box`, `rfw_soup_bowl`):
     - Resolves the source USD tree under `--raw-root/sources/...` via `UsdUtils.ComputeAllDependencies`.
     - Bundles all transitive layers & textures self-contained inside `object.usdz` (for `.usdz`
       objects) or under `<object_dir>/source/` (for `.usd` objects) while preserving exact root
       wrapper physics, mass, centerOfMass, normalize transforms, and articulation joints.
     - Downscales oversized textures (> `--max-tex-res`, default 2048 px) and attaches `OmniPBR.mdl`
       bindings to pure-`UsdPreviewSurface` material layers so Isaac Sim 5.1 renders deterministically.
  2. Dangling host-desktop texture & offline S3 MDL URLs (`Geometry/camera_stand/00000`):
     - Strips `/home/user/Desktop/textures/Image_0.png` (and any host-absolute texture paths),
       binds clean matte-black metal `OmniPBR.mdl` on `wrought_iron` materials, and replaces offline
       `https://omniverse-content-production.s3...` MDL URLs with built-in `OmniPBR.mdl` equivalents.
  3. Extreme unit-scale invisibility (`Geometry/test_tube_slot/00000`):
     - Detects the 100,000x scale mismatch (20,500 m mesh vs 0.205 m `metadata.json` extents that
       pushed the camera beyond the far clip plane), rescales mesh vertices & extents to physical
       meters, removes stray Kit `/Render` prims, and upgrades `Material_001` to standard `OmniPBR.mdl`.
  4. Diagnostics for missing garment textures (`Garment/Top_Long/{00001,00004,00006,00007,00009,00011}`):
     - Records exact missing `./SubUSDs/textures/*_{diffuse,normal}_1001.png` dependencies and checks
       whether any matching texture exists in `Assets/Material/`, `sources/`, or an optional release
       manifest (`174.json.gz`).

Usage:
    python3 scripts/objects/fix_blindspot_defects.py \\
        --raw-root /path/to/raw_assets \\
        --out-staging /path/to/submit_staging \\
        --report /path/to/fix_report.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import posixpath
import re
import shutil
import sys
import tempfile
from typing import Any
import zipfile

from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_asset_library as gate  # noqa: E402

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tga", ".tif", ".tiff", ".webp"})

# Canonical list of the 7 zero-mesh blindspot objects whose sources live in Release #174.
ZERO_MESH_OBJECTS: tuple[str, ...] = (
    "Assets/Object/xuheming/Rigid/popcorn_bucket/00000",
    "Assets/Object/xuheming/Rigid/popcorn_scoop/00000",
    "Assets/Object/RoboDojo/Articulation/projectsim_hw_toolbox_yellow/00000",
    "Assets/Object/RoboDojo/Articulation/rfw_scissors/00000",
    "Assets/Object/RoboDojo/Rigid/rfw_frying_pan/00000",
    "Assets/Object/RoboDojo/Rigid/rfw_parcel_box/00000",
    "Assets/Object/RoboDojo/Rigid/rfw_soup_bowl/00000",
)

CAMERA_STAND_REL = "Assets/Object/RoboDojo/Geometry/camera_stand/00000"
TEST_TUBE_SLOT_REL = "Assets/Object/RoboDojo/Geometry/test_tube_slot/00000"

TOP_LONG_OBJECTS: tuple[str, ...] = (
    "Assets/Object/RoboDojo/Garment/Top_Long/00001",
    "Assets/Object/RoboDojo/Garment/Top_Long/00004",
    "Assets/Object/RoboDojo/Garment/Top_Long/00006",
    "Assets/Object/RoboDojo/Garment/Top_Long/00007",
    "Assets/Object/RoboDojo/Garment/Top_Long/00009",
    "Assets/Object/RoboDojo/Garment/Top_Long/00011",
)

# Material presets used when replacing broken offline S3 MDL URLs on camera_stand/00000.
_OFFLINE_S3_OMNIPBR_PRESETS: dict[str, tuple[tuple[float, float, float], float, float]] = {
    "aluminum_anodized": ((0.72, 0.74, 0.76), 0.85, 0.30),
    "aluminum_cast": ((0.62, 0.64, 0.66), 0.80, 0.42),
    "plastic_abs": ((0.04, 0.04, 0.045), 0.0, 0.45),
}

_SOURCES_SUBPATH_RE = re.compile(r"(?:^|/)(sources/.+)$")


@dataclass
class ObjectFixResult:
    """Structured outcome for repairing or diagnosing a single asset."""

    rel_path: str
    action: str
    status: str  # "fixed", "diagnosed_unrecoverable", "skipped", "error"
    output_entry: str | None = None
    mesh_count: int = 0
    bbox_size: list[float] | None = None
    unresolved_non_builtin: list[str] = field(default_factory=list)
    output_size_bytes: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "action": self.action,
            "status": self.status,
            "output_entry": self.output_entry,
            "mesh_count": self.mesh_count,
            "bbox_size": self.bbox_size,
            "unresolved_non_builtin": self.unresolved_non_builtin,
            "output_size_bytes": self.output_size_bytes,
            "output_size_mb": round(self.output_size_bytes / 1_000_000, 3),
            "notes": self.notes,
        }


def _non_builtin_unresolved(usd_path: Path) -> list[str]:
    """Return all unresolved dependencies reported by `UsdUtils.ComputeAllDependencies` except built-in MDLs."""
    _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd_path)))
    return [str(u) for u in unresolved if not gate.is_builtin_mdl(str(u))]


def _stage_mesh_and_bbox(usd_path: Path) -> tuple[int, list[float] | None]:
    """Open `usd_path` and return `(mesh_count, [dx, dy, dz])` over default/render geometry."""
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return 0, None
    mesh_count = sum(1 for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh))
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    aligned = bc.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedBox()
    if aligned.IsEmpty():
        return mesh_count, None
    sz = aligned.GetSize()
    return mesh_count, [round(float(sz[0]), 6), round(float(sz[1]), 6), round(float(sz[2]), 6)]


def _dir_total_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _extract_sources_subpath(raw_ref: str) -> str | None:
    """Extract `sources/...` suffix from absolute or `../../../../sources/...` USD asset references."""
    norm = raw_ref.strip().replace("\\", "/")
    m = _SOURCES_SUBPATH_RE.search(norm)
    return m.group(1) if m else None


def _copy_and_optimize_image(src: Path, dst: Path, *, max_tex_res: int | None) -> tuple[bool, str | None]:
    """Copy raster image to `dst`, optionally downscaling > `max_tex_res` and optimizing PNG size."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    if ext not in IMAGE_EXTS:
        shutil.copy2(src, dst)
        return False, None

    try:
        with Image.open(src) as im:
            w, h = im.size
            resized = False
            out_im = im
            if max_tex_res is not None and max(w, h) > max_tex_res:
                scale = max_tex_res / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                out_im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                resized = True

            if ext == ".png":
                # Re-encode PNG when resized or uncompressed/bloated (> 4 MB).
                if resized or src.stat().st_size > 4_000_000:
                    out_im.save(dst, format="PNG", optimize=True, compress_level=9)
                    note = (
                        f"{src.name}: {w}x{h} -> {out_im.size[0]}x{out_im.size[1]} "
                        f"({src.stat().st_size / 1e6:.2f} MB -> {dst.stat().st_size / 1e6:.2f} MB)"
                    )
                    return True, note
                shutil.copy2(src, dst)
                return False, None
            if ext in {".jpg", ".jpeg"}:
                if resized:
                    save_im = out_im.convert("RGB") if out_im.mode not in ("RGB", "L") else out_im
                    save_im.save(dst, format="JPEG", quality=92, optimize=True)
                    note = (
                        f"{src.name}: {w}x{h} -> {save_im.size[0]}x{save_im.size[1]} "
                        f"({src.stat().st_size / 1e6:.2f} MB -> {dst.stat().st_size / 1e6:.2f} MB)"
                    )
                    return True, note
                shutil.copy2(src, dst)
                return False, None
            if resized:
                out_im.save(dst)
                return True, f"{src.name}: {w}x{h} -> {out_im.size[0]}x{out_im.size[1]}"
            shutil.copy2(src, dst)
            return False, None
    except Exception:
        shutil.copy2(src, dst)
        return False, None


def _add_omnipbr_to_material(
    stage: Usd.Stage,
    mat: UsdShade.Material,
    *,
    diffuse_rgb: tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    shader_name: str = "OmniPBR",
) -> None:
    """Attach (or update) a clean built-in `OmniPBR.mdl` shader and connect `outputs:mdl:surface`."""
    mat_path = mat.GetPath()
    shader_path = mat_path.AppendChild(shader_name)
    shader = UsdShade.Shader.Define(stage, shader_path)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)

    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_rgb))
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(False)

    out_mdl = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(out_mdl)
    mat.CreateDisplacementOutput("mdl").ConnectToSource(out_mdl)
    mat.CreateVolumeOutput("mdl").ConnectToSource(out_mdl)


def _read_preview_surface_constants(mat_prim: Usd.Prim) -> tuple[tuple[float, float, float], float, float]:
    """Read constant diffuseColor, metallic, roughness from a Material's UsdPreviewSurface (following connections)."""
    diffuse = (0.5, 0.5, 0.5)
    metallic = 0.0
    roughness = 0.5

    mat = UsdShade.Material(mat_prim)
    surf_in = mat.GetSurfaceOutput().GetConnectedSource()
    shader = UsdShade.Shader(surf_in[0].GetPrim()) if surf_in else None
    if shader is None:
        for child in mat_prim.GetChildren():
            if child.IsA(UsdShade.Shader) and UsdShade.Shader(child).GetIdAttr().Get() == "UsdPreviewSurface":
                shader = UsdShade.Shader(child)
                break
    if shader is None:
        return diffuse, metallic, roughness

    def _resolve_input(name: str, default: Any) -> Any:
        inp = shader.GetInput(name)
        if not inp:
            return default
        val = inp.Get()
        if val is not None:
            return val
        conn = inp.GetConnectedSources()
        if conn and conn[0]:
            src_api = conn[0][0].source
            src_name = conn[0][0].sourceName
            src_inp = src_api.GetInput(src_name)
            if src_inp and src_inp.Get() is not None:
                return src_inp.Get()
        return default

    c = _resolve_input("diffuseColor", None)
    if c is not None:
        diffuse = (float(c[0]), float(c[1]), float(c[2]))
    m = _resolve_input("metallic", None)
    if m is not None:
        metallic = float(m)
    r = _resolve_input("roughness", None)
    if r is not None:
        roughness = float(r)
    return diffuse, metallic, roughness


def _upgrade_pure_preview_surface_layer(usd_path: Path) -> int:
    """Attach `OmniPBR.mdl` outputs to solid-color `UsdPreviewSurface` materials lacking MDL bindings."""
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return 0
    upgraded = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        mdl_out = mat.GetSurfaceOutput("mdl")
        if mdl_out and mdl_out.HasConnectedSource():
            continue
        # Only auto-upgrade solid-color PreviewSurface materials (no UsdUVTexture children).
        has_uv_tex = any(
            c.IsA(UsdShade.Shader) and UsdShade.Shader(c).GetIdAttr().Get() == "UsdUVTexture"
            for c in prim.GetChildren()
        )
        if has_uv_tex:
            continue
        diffuse, metallic, roughness = _read_preview_surface_constants(prim)
        _add_omnipbr_to_material(stage, mat, diffuse_rgb=diffuse, metallic=metallic, roughness=roughness)
        upgraded += 1
    if upgraded:
        stage.GetRootLayer().Save()
    return upgraded


def _build_usdz_from_dir(staging_dir: Path, root_rel: str, out_usdz: Path) -> None:
    """Pack `staging_dir` into a spec-compliant uncompressed 64-byte-aligned `.usdz` with `root_rel` first."""
    out_usdz.parent.mkdir(parents=True, exist_ok=True)
    writer_cls = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
    tmp_usdz = out_usdz.with_suffix(".usdz.tmp")
    if tmp_usdz.exists():
        tmp_usdz.unlink()
    writer = writer_cls.CreateNew(str(tmp_usdz))
    root_abs = staging_dir / root_rel
    if not root_abs.is_file():
        raise FileNotFoundError(f"USDZ root entry missing: {root_abs}")
    writer.AddFile(str(root_abs), root_rel.replace("\\", "/"))
    for p in sorted(staging_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(staging_dir).as_posix()
        if rel == root_rel.replace("\\", "/"):
            continue
        writer.AddFile(str(p), rel)
    writer.Save()
    tmp_usdz.replace(out_usdz)


def _rewrite_layer_refs(layer: Sdf.Layer, replacements: dict[str, str]) -> int:
    """Rewrite exact authored reference/payload/sublayer assetPaths in `layer`."""
    changed = 0
    new_subs = []
    sub_changed = False
    for sub in list(layer.subLayerPaths):
        if sub in replacements:
            new_subs.append(replacements[sub])
            sub_changed = True
            changed += 1
        else:
            new_subs.append(sub)
    if sub_changed:
        layer.subLayerPaths[:] = new_subs

    def _visit(spec: Sdf.PrimSpec) -> None:
        nonlocal changed
        for list_attr in ("referenceList", "payloadList"):
            proxy = getattr(spec, list_attr)
            for bucket_name in ("prependedItems", "appendedItems", "explicitItems", "addedItems"):
                items = list(getattr(proxy, bucket_name))
                if not items:
                    continue
                updated = []
                mod = False
                for item in items:
                    if item.assetPath in replacements:
                        cls = Sdf.Reference if list_attr == "referenceList" else Sdf.Payload
                        kwargs: dict[str, Any] = {
                            "assetPath": replacements[item.assetPath],
                            "primPath": item.primPath,
                            "layerOffset": item.layerOffset,
                        }
                        if list_attr == "referenceList" and item.customData:
                            kwargs["customData"] = item.customData
                        updated.append(cls(**kwargs))
                        mod = True
                        changed += 1
                    else:
                        updated.append(item)
                if mod:
                    setattr(proxy, bucket_name, updated)
        for child in spec.nameChildren:
            _visit(child)

    for child in layer.pseudoRoot.nameChildren:
        _visit(child)
    return changed


def _find_primary_usd(obj_dir: Path) -> Path | None:
    for name in ("object.usdz", "object.usd", "object.usda", "object.usdc"):
        cand = obj_dir / name
        if cand.is_file():
            return cand
    return None


def _collect_external_source_refs(layer: Sdf.Layer) -> list[str]:
    """Collect all authored references/payloads in `layer` that point to a `sources/...` path."""
    refs: list[str] = []

    def _visit(spec: Sdf.PrimSpec) -> None:
        if spec.hasReferences:
            for item in spec.referenceList.GetAddedOrExplicitItems():
                if item.assetPath and _extract_sources_subpath(item.assetPath):
                    refs.append(str(item.assetPath))
        if spec.hasPayloads:
            for item in spec.payloadList.GetAddedOrExplicitItems():
                if item.assetPath and _extract_sources_subpath(item.assetPath):
                    refs.append(str(item.assetPath))
        for child in spec.nameChildren:
            _visit(child)

    for child in layer.pseudoRoot.nameChildren:
        _visit(child)
    return refs


def pack_external_ref_object(
    src_obj_dir: Path,
    raw_root: Path,
    dst_obj_dir: Path,
    *,
    rel_path: str,
    max_tex_res: int | None = 2048,
    add_omnipbr: bool = True,
) -> ObjectFixResult:
    """Repair a zero-mesh wrapper object by bundling its `sources/...` dependencies self-contained."""
    primary = _find_primary_usd(src_obj_dir)
    if primary is None:
        return ObjectFixResult(rel_path=rel_path, action="pack_external_ref", status="error", notes=["no primary USD"])

    is_usdz = primary.suffix.lower() == ".usdz"
    notes: list[str] = []

    with tempfile.TemporaryDirectory(prefix="ofw_pack_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if is_usdz:
            with zipfile.ZipFile(primary) as zf:
                names = zf.namelist()
                root_member = next((n for n in names if n.lower().endswith((".usda", ".usd", ".usdc"))), names[0])
                zf.extractall(tmp_dir)
            wrapper_layer_path = tmp_dir / root_member
        else:
            root_member = primary.name
            wrapper_layer_path = tmp_dir / primary.name
            shutil.copy2(primary, wrapper_layer_path)

        wrapper_layer = Sdf.Layer.FindOrOpen(str(wrapper_layer_path))
        if wrapper_layer is None:
            return ObjectFixResult(
                rel_path=rel_path,
                action="pack_external_ref",
                status="error",
                notes=[f"failed to open wrapper layer {wrapper_layer_path}"],
            )

        ext_refs = _collect_external_source_refs(wrapper_layer)
        if not ext_refs:
            return ObjectFixResult(
                rel_path=rel_path,
                action="pack_external_ref",
                status="skipped",
                notes=["no external sources/ references found"],
            )

        replacements: dict[str, str] = {}
        source_bundle_dir = tmp_dir / "source" if is_usdz else (dst_obj_dir / "source")
        if not is_usdz and source_bundle_dir.exists():
            shutil.rmtree(source_bundle_dir)
        source_bundle_dir.mkdir(parents=True, exist_ok=True)

        for raw_ref in sorted(set(ext_refs)):
            src_sub = _extract_sources_subpath(raw_ref)
            assert src_sub is not None
            src_entry = raw_root / src_sub
            if not src_entry.is_file():
                return ObjectFixResult(
                    rel_path=rel_path,
                    action="pack_external_ref",
                    status="error",
                    notes=[f"source entry missing under raw_root: {src_sub}"],
                )

            layers, assets, unres = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(src_entry)))
            non_builtin_unres = [str(u) for u in unres if not gate.is_builtin_mdl(str(u))]
            if non_builtin_unres:
                return ObjectFixResult(
                    rel_path=rel_path,
                    action="pack_external_ref",
                    status="error",
                    notes=[f"source entry {src_sub} itself has unresolved deps: {non_builtin_unres}"],
                )

            # Determine common root directory across all transitive source layers and assets.
            dep_paths: list[Path] = [src_entry.resolve()]
            for lyr in layers:
                lp = Path(lyr.realPath or lyr.identifier)
                if lp.is_file():
                    dep_paths.append(lp.resolve())
            for ast in assets:
                ap = Path(str(ast))
                if ap.is_file():
                    dep_paths.append(ap.resolve())

            dep_paths = sorted(set(dep_paths))
            common_root = Path(posixpath.commonpath([p.as_posix() for p in dep_paths]))
            if common_root.is_file():
                common_root = common_root.parent

            # Copy all transitive dependencies into source_bundle_dir preserving relative layout.
            copied_usd_layers: list[Path] = []
            for dp in dep_paths:
                rel_dp = dp.relative_to(common_root)
                target_dp = source_bundle_dir / rel_dp
                target_dp.parent.mkdir(parents=True, exist_ok=True)
                if dp.suffix.lower() in IMAGE_EXTS:
                    optimized, img_note = _copy_and_optimize_image(dp, target_dp, max_tex_res=max_tex_res)
                    if optimized and img_note:
                        notes.append(f"optimized texture {img_note}")
                else:
                    shutil.copy2(dp, target_dp)
                    if dp.suffix.lower() in {".usd", ".usda", ".usdc"}:
                        copied_usd_layers.append(target_dp)

            # Optionally attach OmniPBR.mdl to pure-UsdPreviewSurface material layers (e.g. rfw_scissors).
            if add_omnipbr:
                for cl in copied_usd_layers:
                    if cl.name.lower() in {"materials.usda", "materials.usd"}:
                        n_up = _upgrade_pure_preview_surface_layer(cl)
                        if n_up:
                            notes.append(f"added OmniPBR.mdl to {n_up} material(s) in {cl.name}")

            rel_entry = src_entry.resolve().relative_to(common_root).as_posix()
            replacements[raw_ref] = f"./source/{rel_entry}"
            notes.append(f"bundled {len(dep_paths)} dep(s) from {src_sub} -> ./source/{rel_entry}")

        n_rewritten = _rewrite_layer_refs(wrapper_layer, replacements)
        wrapper_layer.Save()
        notes.append(f"rewrote {n_rewritten} external reference(s)")

        dst_obj_dir.mkdir(parents=True, exist_ok=True)
        if is_usdz:
            out_path = dst_obj_dir / "object.usdz"
            _build_usdz_from_dir(tmp_dir, root_member, out_path)
        else:
            out_path = dst_obj_dir / primary.name
            shutil.copy2(wrapper_layer_path, out_path)

    unresolved = _non_builtin_unresolved(out_path)
    mesh_count, bbox_size = _stage_mesh_and_bbox(out_path)
    status = "fixed" if (not unresolved and mesh_count > 0) else "error"
    return ObjectFixResult(
        rel_path=rel_path,
        action="pack_external_ref",
        status=status,
        output_entry=out_path.name,
        mesh_count=mesh_count,
        bbox_size=bbox_size,
        unresolved_non_builtin=unresolved,
        output_size_bytes=_dir_total_bytes(dst_obj_dir),
        notes=notes,
    )


def fix_camera_stand_materials(
    src_obj_dir: Path,
    dst_obj_dir: Path,
    *,
    rel_path: str = CAMERA_STAND_REL,
) -> ObjectFixResult:
    """Remove dangling desktop texture & offline S3 MDL URLs from `Geometry/camera_stand/00000`."""
    src_usd = src_obj_dir / "object.usd"
    if not src_usd.is_file():
        return ObjectFixResult(
            rel_path=rel_path, action="fix_camera_stand", status="error", notes=["missing object.usd"]
        )

    dst_obj_dir.mkdir(parents=True, exist_ok=True)
    out_usd = dst_obj_dir / "object.usd"
    shutil.copy2(src_usd, out_usd)

    stage = Usd.Stage.Open(str(out_usd))
    if stage is None:
        return ObjectFixResult(
            rel_path=rel_path, action="fix_camera_stand", status="error", notes=["failed to open USD"]
        )

    notes: list[str] = []
    prims_to_remove: list[Sdf.Path] = []

    # 1. Disconnect and remove any UsdUVTexture referencing hardcoded absolute host paths (e.g. /home/user/...).
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(prim)
        file_in = sh.GetInput("file")
        if file_in and file_in.Get() is not None:
            ap = file_in.Get()
            raw_p = ap.path if isinstance(ap, Sdf.AssetPath) else str(ap)
            if gate.is_hardcoded_absolute_path(raw_p):
                parent_mat_prim = prim.GetParent()
                notes.append(f"removed hardcoded texture {raw_p!r} from {prim.GetPath()}")
                # Disconnect any sibling shader input connected to this texture shader.
                if parent_mat_prim:
                    for sibling in parent_mat_prim.GetChildren():
                        if not sibling.IsA(UsdShade.Shader) or sibling == prim:
                            continue
                        sib_sh = UsdShade.Shader(sibling)
                        for inp in sib_sh.GetInputs():
                            conns = inp.GetConnectedSources()
                            if conns and conns[0]:
                                for c in conns[0]:
                                    if c.source.GetPath() == prim.GetPath():
                                        inp.DisconnectSource()
                prims_to_remove.append(prim.GetPath())

    for rpath in prims_to_remove:
        stage.RemovePrim(rpath)

    # 2. Replace offline S3 MDL URLs (`https://omniverse-content-production.s3...`) with built-in OmniPBR.mdl.
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(prim)
        src_attr = prim.GetAttribute("info:mdl:sourceAsset")
        if src_attr and src_attr.HasAuthoredValue():
            ap = src_attr.Get()
            raw_p = ap.path if isinstance(ap, Sdf.AssetPath) else str(ap or "")
            if "omniverse-content-production.s3" in raw_p or raw_p.startswith("http"):
                sub_attr = prim.GetAttribute("info:mdl:sourceAsset:subIdentifier")
                sub_id = str(sub_attr.Get() or "").lower() if sub_attr else ""
                preset = _OFFLINE_S3_OMNIPBR_PRESETS.get(sub_id, ((0.55, 0.57, 0.60), 0.7, 0.38))
                rgb, metal, rough = preset
                sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
                sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
                sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
                sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metal))
                sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(rough))
                sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
                sh.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
                notes.append(f"replaced offline S3 MDL {raw_p!r} on {prim.GetPath()} with OmniPBR.mdl")

    # 3. Bind clean matte-black metal OmniPBR on wrought_iron* and OmniPBR on all pure-UsdPreviewSurface materials.
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        name_low = prim.GetName().lower()
        if "wrought_iron" in name_low:
            matte_black_metal = (0.03, 0.03, 0.035)
            _add_omnipbr_to_material(
                stage,
                mat,
                diffuse_rgb=matte_black_metal,
                metallic=0.85,
                roughness=0.42,
            )
            # Keep PreviewSurface consistent with matte-black metal too.
            for child in prim.GetChildren():
                if child.IsA(UsdShade.Shader) and UsdShade.Shader(child).GetIdAttr().Get() == "UsdPreviewSurface":
                    ps = UsdShade.Shader(child)
                    ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*matte_black_metal))
                    ps.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.85)
                    ps.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
            notes.append(f"bound matte-black metal OmniPBR.mdl on {prim.GetPath()}")
        else:
            mdl_out = mat.GetSurfaceOutput("mdl")
            if not (mdl_out and mdl_out.HasConnectedSource()):
                diffuse, metallic, roughness = _read_preview_surface_constants(prim)
                _add_omnipbr_to_material(stage, mat, diffuse_rgb=diffuse, metallic=metallic, roughness=roughness)
                notes.append(f"added OmniPBR.mdl binding on {prim.GetPath()}")

    stage.GetRootLayer().Save()

    unresolved = _non_builtin_unresolved(out_usd)
    mesh_count, bbox_size = _stage_mesh_and_bbox(out_usd)
    status = "fixed" if (not unresolved and mesh_count > 0) else "error"
    return ObjectFixResult(
        rel_path=rel_path,
        action="fix_camera_stand",
        status=status,
        output_entry=out_usd.name,
        mesh_count=mesh_count,
        bbox_size=bbox_size,
        unresolved_non_builtin=unresolved,
        output_size_bytes=_dir_total_bytes(dst_obj_dir),
        notes=notes,
    )


def _target_extents_from_metadata(meta_path: Path) -> list[float] | None:
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    for cand in (
        (meta.get("geometry") or {}).get("aligned_bbox", {}).get("extents"),
        (meta.get("physics") or {}).get("size"),
    ):
        if isinstance(cand, list) and len(cand) == 3 and all(isinstance(v, int | float) and v > 0 for v in cand):
            return [float(v) for v in cand]
    return None


def fix_test_tube_slot_scale_and_material(
    src_obj_dir: Path,
    dst_obj_dir: Path,
    *,
    rel_path: str = TEST_TUBE_SLOT_REL,
) -> ObjectFixResult:
    """Fix 100,000x unit-scale blowup and upgrade material on `Geometry/test_tube_slot/00000`."""
    src_usdz = src_obj_dir / "object.usdz"
    if not src_usdz.is_file():
        return ObjectFixResult(
            rel_path=rel_path,
            action="fix_test_tube_slot",
            status="error",
            notes=["missing object.usdz"],
        )

    notes: list[str] = []
    target_extents = _target_extents_from_metadata(src_obj_dir / "metadata.json")

    with tempfile.TemporaryDirectory(prefix="ofw_slot_") as tmp_str:
        tmp_dir = Path(tmp_str)
        with zipfile.ZipFile(src_usdz) as zf:
            names = zf.namelist()
            root_member = next((n for n in names if n.lower().endswith((".usdc", ".usda", ".usd"))), names[0])
            zf.extractall(tmp_dir)

        layer_path = tmp_dir / root_member
        stage = Usd.Stage.Open(str(layer_path))
        if stage is None:
            return ObjectFixResult(
                rel_path=rel_path,
                action="fix_test_tube_slot",
                status="error",
                notes=[f"failed to open {layer_path}"],
            )

        # Inspect BOTH authored BBoxCache (uses stale `extent`) AND actual vertex `points` bounds.
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        bb = bc.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedBox()
        authored_sz = [float(bb.GetSize()[i]) for i in range(3)] if not bb.IsEmpty() else None

        # Compute actual points bounding box across all meshes.
        pt_min = [math.inf, math.inf, math.inf]
        pt_max = [-math.inf, -math.inf, -math.inf]
        has_pts = False
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if pts is not None and len(pts) > 0:
                    has_pts = True
                    for p in pts:
                        for ax in range(3):
                            v = float(p[ax])
                            if v < pt_min[ax]:
                                pt_min[ax] = v
                            if v > pt_max[ax]:
                                pt_max[ax] = v
        if not has_pts:
            return ObjectFixResult(
                rel_path=rel_path,
                action="fix_test_tube_slot",
                status="error",
                notes=["no mesh vertices found in test_tube_slot"],
            )
        pts_sz = [pt_max[i] - pt_min[i] for i in range(3)]

        # Only rescale vertices if actual `points` themselves mismatch `metadata.json` extents;
        # otherwise recomputing stale `extent` from actual `points` fixes the 100,000x BBoxCache blowup.
        scale_factor = 1.0
        if target_extents is not None:
            ratios = [target_extents[i] / pts_sz[i] for i in range(3) if pts_sz[i] > 1e-9]
            if ratios:
                median_ratio = sorted(ratios)[len(ratios) // 2]
                if median_ratio < 0.01 or median_ratio > 100.0:
                    log10 = round(math.log10(median_ratio))
                    pow10 = 10.0**log10
                    scale_factor = pow10 if abs(median_ratio - pow10) / pow10 < 0.01 else median_ratio
        elif max(pts_sz) > 1000.0:
            scale_factor = 1e-5

        recomputed_meshes = 0
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                pts = mesh.GetPointsAttr().Get()
                if pts is not None and len(pts) > 0:
                    if scale_factor != 1.0:
                        pts = Vt.Vec3fArray(
                            [Gf.Vec3f(p[0] * scale_factor, p[1] * scale_factor, p[2] * scale_factor) for p in pts]
                        )
                        mesh.GetPointsAttr().Set(pts)
                    ext = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
                    if ext:
                        mesh.GetExtentAttr().Set(ext)
                        recomputed_meshes += 1

        if scale_factor != 1.0:
            notes.append(
                f"rescaled {recomputed_meshes} mesh(es) by {scale_factor:g} and recomputed extent "
                f"(raw points {[round(v, 4) for v in pts_sz]} m -> target {target_extents})"
            )
        else:
            notes.append(
                f"recomputed stale extent on {recomputed_meshes} mesh(es) from physical points "
                f"(stale BBoxCache {[round(v, 2) for v in authored_sz] if authored_sz else None} m -> "
                f"actual points {[round(v, 4) for v in pts_sz]} m)"
            )

        # Remove stray Omniverse Kit /Render prims left over from viewport export.
        render_prim = stage.GetPrimAtPath("/Render")
        if render_prim and render_prim.IsValid():
            stage.RemovePrim("/Render")
            notes.append("removed stray /Render viewport prims")

        # Upgrade gltf/pbr.mdl Material_001 to standard OmniPBR.mdl + PreviewSurface and bind fallback on visual mesh.
        mat_prim = stage.GetPrimAtPath("/root/Looks/Material_001")
        if mat_prim and mat_prim.IsValid():
            rgb = (0.07450217, 0.22875807, 0.80010176)
            metallic = 0.0
            roughness = 0.5
            for child in list(mat_prim.GetChildren()):
                if child.IsA(UsdShade.Shader):
                    sh = UsdShade.Shader(child)
                    c_in = sh.GetInput("base_color_factor")
                    if c_in and c_in.Get() is not None:
                        c = c_in.Get()
                        rgb = (float(c[0]), float(c[1]), float(c[2]))
                    m_in = sh.GetInput("metallic_factor")
                    if m_in and m_in.Get() is not None:
                        metallic = float(m_in.Get())
                    r_in = sh.GetInput("roughness_factor")
                    if r_in and r_in.Get() is not None:
                        roughness = float(r_in.Get())
                    stage.RemovePrim(child.GetPath())

            mat = UsdShade.Material(mat_prim)
            _add_omnipbr_to_material(stage, mat, diffuse_rgb=rgb, metallic=metallic, roughness=roughness)
            # Also add clean UsdPreviewSurface fallback
            ps = UsdShade.Shader.Define(stage, mat_prim.GetPath().AppendChild("PreviewSurface"))
            ps.CreateIdAttr("UsdPreviewSurface")
            ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            ps.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            ps.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            ps.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
            mat.CreateSurfaceOutput().ConnectToSource(ps.CreateOutput("surface", Sdf.ValueTypeNames.Token))

            # Bind Material_001 on /root/visual/model so the 936 `None` GeomSubset faces also get shaded.
            vis_mesh = stage.GetPrimAtPath("/root/visual/model")
            if vis_mesh and vis_mesh.IsValid():
                UsdShade.MaterialBindingAPI.Apply(vis_mesh).Bind(mat)
                notes.append("upgraded Material_001 from gltf/pbr.mdl to OmniPBR.mdl and bound on /root/visual/model")

        stage.GetRootLayer().Save()

        dst_obj_dir.mkdir(parents=True, exist_ok=True)
        out_usdz = dst_obj_dir / "object.usdz"
        _build_usdz_from_dir(tmp_dir, root_member, out_usdz)

    unresolved = _non_builtin_unresolved(out_usdz)
    mesh_count, bbox_size = _stage_mesh_and_bbox(out_usdz)
    size_ok = bbox_size is not None and max(bbox_size) < 10.0 and min(bbox_size) > 1e-4
    status = "fixed" if (not unresolved and mesh_count > 0 and size_ok) else "error"
    return ObjectFixResult(
        rel_path=rel_path,
        action="fix_test_tube_slot",
        status=status,
        output_entry=out_usdz.name,
        mesh_count=mesh_count,
        bbox_size=bbox_size,
        unresolved_non_builtin=unresolved,
        output_size_bytes=_dir_total_bytes(dst_obj_dir),
        notes=notes,
    )


def diagnose_top_long_garments(
    raw_root: Path,
    *,
    release_files: set[str] | None = None,
) -> list[ObjectFixResult]:
    """Diagnose `Garment/Top_Long/*` dangling `*_diffuse_1001.png` / `*_normal_1001.png` textures."""
    results: list[ObjectFixResult] = []
    local_pool = [p.as_posix() for p in raw_root.rglob("*.png")] if raw_root.is_dir() else []

    for rel_path in TOP_LONG_OBJECTS:
        obj_dir = raw_root / rel_path
        primary = _find_primary_usd(obj_dir)
        if primary is None:
            results.append(
                ObjectFixResult(
                    rel_path=rel_path,
                    action="diagnose_top_long",
                    status="skipped",
                    notes=["object directory not staged in raw_root"],
                )
            )
            continue

        unres = _non_builtin_unresolved(primary)
        mesh_count, bbox_size = _stage_mesh_and_bbox(primary)
        missing_basenames: list[str] = []
        for u in unres:
            inner = u[u.rfind("[") + 1 : -1] if "[" in u and u.endswith("]") else u
            missing_basenames.append(posixpath.basename(inner.replace("\\", "/")))

        matches_in_release: dict[str, list[str]] = {}
        for base in sorted(set(missing_basenames)):
            hits: list[str] = []
            if release_files is not None:
                hits.extend(sorted(k for k in release_files if k.endswith("/" + base) or k == base))
            else:
                hits.extend(sorted(p for p in local_pool if p.endswith("/" + base)))
            matches_in_release[base] = hits

        any_found = any(bool(v) for v in matches_in_release.values())
        notes = [
            f"missing textures inside object.usdz: {sorted(set(missing_basenames))}",
            f"found_in_material_or_sources: {any_found}",
        ]
        if not any_found:
            notes.append(
                "root_cause: object.usdz contains only binary object.usd referencing ./SubUSDs/textures/"
                "*_{diffuse,normal}_1001.png, which were omitted during USDZ packaging and are absent from "
                "Assets/Material/ and sources/ across Release #174 (requires upstream GarmentLab texture re-import "
                "or explicit replacement fabric material decision)"
            )
        results.append(
            ObjectFixResult(
                rel_path=rel_path,
                action="diagnose_top_long",
                status="diagnosed_unrecoverable" if not any_found else "fixed",
                output_entry=primary.name,
                mesh_count=mesh_count,
                bbox_size=bbox_size,
                unresolved_non_builtin=unres,
                output_size_bytes=_dir_total_bytes(obj_dir),
                notes=notes,
            )
        )
    return results


def _load_release_manifest_keys(manifest_path: Path | None) -> set[str] | None:
    if manifest_path is None or not manifest_path.is_file():
        return None
    opener = gzip.open if manifest_path.suffix == ".gz" else open
    with opener(manifest_path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    files = data.get("files", data)
    return set(files.keys()) if isinstance(files, dict) else set(files)


def run_all_fixes(
    raw_root: Path,
    out_staging: Path,
    *,
    max_tex_res: int | None = 2048,
    release_manifest: Path | None = None,
) -> dict[str, Any]:
    """Execute all targeted blindspot repairs and garment diagnostics."""
    results: list[ObjectFixResult] = []

    for rel_path in ZERO_MESH_OBJECTS:
        src_dir = raw_root / rel_path
        if not src_dir.is_dir():
            results.append(
                ObjectFixResult(rel_path=rel_path, action="pack_external_ref", status="skipped", notes=["not present"])
            )
            continue
        dst_dir = out_staging / rel_path
        results.append(
            pack_external_ref_object(
                src_dir,
                raw_root,
                dst_dir,
                rel_path=rel_path,
                max_tex_res=max_tex_res,
            )
        )

    cs_src = raw_root / CAMERA_STAND_REL
    if cs_src.is_dir():
        results.append(fix_camera_stand_materials(cs_src, out_staging / CAMERA_STAND_REL))

    tts_src = raw_root / TEST_TUBE_SLOT_REL
    if tts_src.is_dir():
        results.append(fix_test_tube_slot_scale_and_material(tts_src, out_staging / TEST_TUBE_SLOT_REL))

    rel_keys = _load_release_manifest_keys(release_manifest)
    results.extend(diagnose_top_long_garments(raw_root, release_files=rel_keys))

    fixed_cnt = sum(1 for r in results if r.status == "fixed")
    diag_cnt = sum(1 for r in results if r.status == "diagnosed_unrecoverable")
    err_cnt = sum(1 for r in results if r.status == "error")
    return {
        "schema_version": 1,
        "raw_root": str(raw_root),
        "out_staging": str(out_staging),
        "max_tex_res": max_tex_res,
        "summary": {
            "total": len(results),
            "fixed": fixed_cnt,
            "diagnosed_unrecoverable": diag_cnt,
            "errors": err_cnt,
        },
        "results": [r.to_dict() for r in results],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Root directory containing Assets/Object/... and sources/... staged from the asset release",
    )
    parser.add_argument(
        "--out-staging",
        type=Path,
        required=True,
        help="Destination directory for repaired incremental submit_staging/ artifacts",
    )
    parser.add_argument(
        "--max-tex-res",
        type=int,
        default=2048,
        help="Maximum texture resolution when bundling external textures (default: 2048; 0 disables downscaling)",
    )
    parser.add_argument(
        "--release-manifest",
        type=Path,
        default=None,
        help="Optional Release JSON/JSON.GZ manifest (e.g. 174.json.gz) for exhaustive Top_Long texture lookup",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to write structured JSON repair & diagnosis report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    max_res = None if args.max_tex_res <= 0 else args.max_tex_res
    report = run_all_fixes(
        args.raw_root,
        args.out_staging,
        max_tex_res=max_res,
        release_manifest=args.release_manifest,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["summary"]["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
