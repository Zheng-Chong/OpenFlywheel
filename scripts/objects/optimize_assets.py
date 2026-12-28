#!/usr/bin/env python3
"""Production-grade USD/USDZ object asset optimizer and high-to-low normal/AO baker.

Two-tier optimization pipeline with strict physics & geometry safety gates:

Tier 1 (Texture & Package Optimization — zero geometry risk):
  - Parses all reachable USD layers and referenced MDL modules (including NVIDIA vMaterials
    multi-variant `.mdl` libraries where only one `subIdentifier` is active).
  - Prunes unreferenced textures, orphan unbound materials, and unused MDL variant blocks.
  - Downsamples textures by physical object dimension (<= 0.30 m -> 1024 px, > 0.30 m -> 2048 px,
    overridable via `--max-tex-res`).
  - Channel-safe re-encoding:
      * Albedo/BaseColor/Emissive without meaningful alpha -> JPEG (quality=88, only if smaller)
      * Albedo with meaningful alpha (min alpha < 252) -> optimized 8-bit RGBA PNG
      * Grayscale Roughness/Metallic/AO/Opacity -> single-channel 8-bit `L` PNG
      * Multi-channel packed maps (ORM, edgewear/gaps) -> 8-bit RGB PNG (or preserved format)
      * Normal maps -> ALWAYS 8-bit RGB PNG (never JPEG)
  - Converts ASCII `.usda` layers to binary `.usdc` crate format (lossless, faster load).
  - Atomically rewrites all USD & MDL texture paths and asserts zero unresolved local
    dependencies via `UsdUtils.ComputeAllDependencies`.

Tier 2 (High-Poly Visual Decimation & Normal/AO Baking — rigid/clutter/articulation >= 5 MB):
  - Hard safety gate: automatically skips `Deformable`, `Garment`, `Dynamic`, `Fluid` assets
    and any stage containing deformable/cloth physics schemas.
  - 100% verbatim preservation of all `UsdPhysics.CollisionAPI` collision geometry (`points`,
    `faceVertexCounts`, `faceVertexIndices` are NEVER modified). Optional stripping of unused
    shading-only attributes (`normals`, `primvars:st*`) on strictly non-rendered (`guide` /
    `invisible`) collision prims only.
  - Multi-material `UsdGeom.Subset`-aware QEM decimation (`open3d` with high `boundary_weight`,
    falling back to pure-NumPy/SciPy vertex clustering when `open3d` is absent).
  - Supports both `preserve_uv` (barycentric UV transfer) and `reunwrap_bake` (`xatlas` UV
    unwrapping + raycast/closest-point Tangent-Space Normal & optional AO baking with UV gutter
    dilation).
  - Symmetric Hausdorff / p99 surface deviation gate with automatic triangle-budget retry and
    rollback to original mesh if deviation exceeds threshold.

Subcommands:
  - Optimize one asset:
      python scripts/objects/optimize_assets.py optimize INPUT_DIR --out OUTPUT_DIR [options]
  - Batch optimize:
      python scripts/objects/optimize_assets.py batch LIST_OR_ROOT --out-root OUTPUT_ROOT [options]
  - Project full-library storage savings from a release manifest (.json.gz):
      python scripts/objects/optimize_assets.py --project-savings /path/to/174.json.gz [--json out.json]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any
import uuid
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt
except ImportError:  # pragma: no cover - environments without standalone pxr
    Gf = Sdf = Usd = UsdGeom = UsdPhysics = UsdShade = UsdUtils = Vt = None  # type: ignore[assignment]

try:
    import open3d as o3d  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional on pure-CPU local Mac
    o3d = None

try:
    import xatlas  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional on pure-CPU local Mac
    xatlas = None

try:
    import cv2  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    cv2 = None

# ---- Constants & Safety Gate Defaults ----

TIER2_FORBIDDEN_KINDS = frozenset({"Deformable", "Garment", "Dynamic", "Fluid"})
DEFORMABLE_SCHEMA_SUBSTRINGS = (
    "DeformableBody",
    "DeformableSurface",
    "ParticleCloth",
    "ClothAPI",
    "FEMCloth",
)

BUILTIN_MDL_ALLOWLIST = frozenset(
    {
        "omnipbr.mdl",
        "omniglass.mdl",
        "omnisurface.mdl",
        "omnisurfacelite.mdl",
        "omnipbr_clearcoat.mdl",
        "omnipbr_opacity.mdl",
        "omnihair.mdl",
        "omniemissive.mdl",
        "omnigeneric.mdl",
        "base.mdl",
        "gltf/pbr.mdl",
        "pbr.mdl",
        "usdpreviewsurface.mdl",
        "aperaturepbr.mdl",
        "aperturepbr.mdl",
    }
)

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tga", ".tif", ".tiff", ".webp"})
USD_EXTS = frozenset({".usd", ".usda", ".usdc", ".usdz"})
PRESERVED_METADATA_FILES = frozenset({"metadata.json", "description.json", "spec.json", "thumbnail.png"})

SMALL_OBJECT_DIM_M = 0.30
SMALL_OBJECT_MAX_TEX_RES = 1024
LARGE_OBJECT_MAX_TEX_RES = 2048

DEFAULT_JPEG_QUALITY = 88
DEFAULT_TIER2_MIN_MB = 5.0
DEFAULT_TIER2_MIN_TRIS = 5000
DEFAULT_MAX_HAUSDORFF_RATIO = 0.025  # 2.5% of bounding-box diagonal
DEFAULT_MAX_P99_RATIO = 0.012  # 1.2% of bounding-box diagonal
DEFAULT_MAX_UV_SEAM_AREA_FRAC = 0.08  # Max 3D surface-area fraction of cross-UV-island stretched tris
DEFAULT_MAX_UV_SEAM_TRI_FRAC = 0.15  # Max triangle-count fraction (when area_frac > 0.05)
DEFAULT_MAX_UV_AREA_RATIO = 5.0  # Max ratio of decimated UV area sum to original UV area sum

# Empirical compression projections for --project-savings (calibrated against 5090 benchmarks)
# Tier 1 ratios reflect conservative average remaining fraction for each bucket.
PROJECTION_DEFAULTS = {
    "unpacked_tex_keep_ratio": 0.12,  # 4K PNG textures -> 1K/2K JPEG/L-PNG/8-bit Normal (~88% saved)
    "usdz_heavy_tex_keep_ratio": 0.22,  # >=20MB USDZ (often 4K/8K textures + unused MDL bundles, ~78% saved)
    "usdz_medium_keep_ratio": 0.45,  # 5-20MB USDZ (~55% saved)
    "usdz_small_keep_ratio": 0.78,  # <5MB USDZ (~22% saved)
    "tier2_heavy_geom_keep_ratio": 0.28,  # >=5MB rigid/clutter high-poly USD geometry (~72% saved)
}


@dataclass
class OptimizeConfig:
    """Configuration for asset optimization."""

    tier1: bool = True
    tier2: bool = True
    max_tex_res: int | None = None
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    fast_png: bool = False
    prune_unbound_materials: bool = True
    prune_mdl_variants: bool = True
    convert_usda_to_usdc: bool = True
    strip_collision_shading: bool = True
    tier2_min_mb: float = DEFAULT_TIER2_MIN_MB
    tier2_min_tris: int = DEFAULT_TIER2_MIN_TRIS
    target_tris: int | None = None
    tier2_mode: str = "preserve_uv"  # "preserve_uv" or "reunwrap_bake"
    bake_normal: bool = True
    bake_ao: bool = False
    bake_res: int = 1024
    max_hausdorff_ratio: float = DEFAULT_MAX_HAUSDORFF_RATIO
    max_p99_ratio: float = DEFAULT_MAX_P99_RATIO
    protect_uv_seams: bool = True
    max_uv_seam_area_frac: float = DEFAULT_MAX_UV_SEAM_AREA_FRAC
    max_uv_seam_tri_frac: float = DEFAULT_MAX_UV_SEAM_TRI_FRAC
    max_uv_area_ratio: float = DEFAULT_MAX_UV_AREA_RATIO
    force_tier2: bool = False


@dataclass
class MeshOptRecord:
    """Per-mesh Tier 2 decimation & baking telemetry."""

    prim_path: str
    orig_tris: int
    opt_tris: int
    orig_verts: int
    opt_verts: int
    status: str  # "decimated_*", "skipped_*", "rolled_back_deviation", "rolled_back_uv_seam"
    hausdorff_ratio: float | None = None
    p99_ratio: float | None = None
    uv_seam_area_frac: float | None = None
    uv_seam_tri_frac: float | None = None
    uv_area_ratio: float | None = None
    baked_normal: str | None = None
    baked_ao: str | None = None
    num_subsets: int = 0


@dataclass
class AssetOptReport:
    """Full optimization telemetry for one object asset."""

    input_dir: str
    output_dir: str
    asset_kind: str
    max_dim_m: float
    tex_res_cap: int
    orig_bytes: int
    opt_bytes: int
    orig_visual_tris: int
    opt_visual_tris: int
    orig_collision_tris: int
    opt_collision_tris: int
    tier1_applied: bool = False
    tier2_applied: bool = False
    tier2_skip_reason: str | None = None
    pruned_files: list[str] = field(default_factory=list)
    pruned_materials: list[str] = field(default_factory=list)
    pruned_mdl_variants: list[str] = field(default_factory=list)
    textures_optimized: list[dict[str, Any]] = field(default_factory=list)
    meshes: list[MeshOptRecord] = field(default_factory=list)
    unresolved_local_deps: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def compression_ratio(self) -> float:
        return (self.orig_bytes / self.opt_bytes) if self.opt_bytes > 0 else 0.0

    @property
    def saved_pct(self) -> float:
        return (1.0 - self.opt_bytes / self.orig_bytes) * 100.0 if self.orig_bytes > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["orig_mb"] = round(self.orig_bytes / 1_000_000, 3)
        d["opt_mb"] = round(self.opt_bytes / 1_000_000, 3)
        d["compression_ratio"] = round(self.compression_ratio, 3)
        d["saved_pct"] = round(self.saved_pct, 2)
        return d


# =============================================================================
# Helper Utilities: USD, Paths, Classification, Packing
# =============================================================================


def _require_pxr() -> None:
    if Usd is None:
        raise RuntimeError("pxr (usd-core or Isaac Sim) is required to optimize USD assets")


def _usdz_zip_writer():
    return getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter


def pack_usdz(package: Path, entries: list[tuple[Path, str]]) -> Path:
    """Create a USDZ archive with root USD entry first using USD's aligned ZipFileWriter."""
    _require_pxr()
    package = Path(package)
    package.parent.mkdir(parents=True, exist_ok=True)
    tmp = package.with_name(f".{package.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    writer = _usdz_zip_writer().CreateNew(str(tmp))
    try:
        for src_path, archive_name in entries:
            arc = archive_name.replace("\\", "/").lstrip("./")
            if not writer.AddFile(str(src_path), arc):
                raise RuntimeError(f"USDZ packaging failed for {arc}")
        writer.Save()
        os.replace(tmp, package)
    except BaseException:
        try:
            writer.Discard()
        except Exception:
            pass
        tmp.unlink(missing_ok=True)
        raise
    return package


def find_root_usd(asset_dir: Path) -> Path:
    """Locate the primary USD entry file inside an object asset directory."""
    for name in ("object.usdz", "object.usd", "object.usdc", "object.usda"):
        cand = asset_dir / name
        if cand.is_file():
            return cand
    usds = sorted(p for p in asset_dir.iterdir() if p.is_file() and p.suffix.lower() in USD_EXTS)
    if usds:
        return usds[0]
    raise FileNotFoundError(f"No object USD/USDZ file found in {asset_dir}")


def dir_total_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def classify_asset_kind(asset_dir: Path, stage=None, metadata: dict[str, Any] | None = None) -> str:
    """Infer asset kind (Rigid, Clutter, Dynamic, Deformable, Garment, Articulation, etc.)."""
    known = ("Deformable", "Garment", "Dynamic", "Fluid", "Articulation", "Clutter", "Rigid", "Geometry", "Newton")
    parts = set(asset_dir.parts)
    for k in known:
        if k in parts:
            return k
    if metadata:
        for key in ("kind", "asset_kind", "type", "object_type"):
            val = str(metadata.get(key, "")).strip()
            for k in known:
                if val.lower() == k.lower():
                    return k
    if stage is not None:
        if stage_has_deformable_schema(stage):
            return "Deformable"
    return "Rigid"


def _prim_schema_names(prim) -> list[str]:
    """Return applied schema names including unregistered plugins (e.g. PhysxDeformableBodyAPI on cpu usd-core)."""
    names = list(prim.GetAppliedSchemas())
    meta = prim.GetMetadata("apiSchemas")
    if meta is not None:
        if hasattr(meta, "GetAddedOrExplicitItems"):
            names.extend(str(x) for x in meta.GetAddedOrExplicitItems())
        else:
            names.append(str(meta))
    return names


def stage_has_deformable_schema(stage) -> bool:
    for prim in stage.Traverse():
        for schema in _prim_schema_names(prim):
            if any(sub in schema for sub in DEFORMABLE_SCHEMA_SUBSTRINGS):
                return True
    return False


def get_object_max_dim_m(asset_dir: Path, stage=None, metadata: dict[str, Any] | None = None) -> float:
    """Determine physical maximum bounding-box extent in metres."""
    if metadata is None:
        meta_path = asset_dir / "metadata.json"
        if meta_path.is_file():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                metadata = {}
    if metadata:
        for candidate in (
            metadata.get("physics", {}).get("size"),
            metadata.get("geometry", {}).get("aligned_bbox", {}).get("extents"),
            metadata.get("geometry", {}).get("oriented_bbox", {}).get("extents"),
        ):
            if isinstance(candidate, (list, tuple)) and len(candidate) == 3:
                vals = [abs(float(x)) for x in candidate if x is not None]
                if len(vals) == 3 and max(vals) > 0:
                    return max(vals)
    if stage is not None:
        try:
            mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            bbox = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
            if not bbox.IsEmpty():
                sz = bbox.GetSize()
                dim = max(abs(float(sz[0])), abs(float(sz[1])), abs(float(sz[2]))) * mpu
                if dim > 0:
                    return dim
        except Exception:
            pass
    return 0.5  # conservative medium default


def auto_tex_res_cap(max_dim_m: float, override: int | None = None) -> int:
    if override is not None and override > 0:
        return int(override)
    return SMALL_OBJECT_MAX_TEX_RES if max_dim_m <= SMALL_OBJECT_DIM_M else LARGE_OBJECT_MAX_TEX_RES


def auto_target_tris(max_dim_m: float, num_subsets: int = 0, override: int | None = None) -> int:
    if override is not None and override > 0:
        return int(override)
    if max_dim_m <= 0.15:
        base = 4000
    elif max_dim_m <= 0.50:
        base = 8000
    else:
        base = 15000
    if num_subsets >= 10:
        base = min(15000, max(base, 12000))
    return base


def is_builtin_mdl(asset_path: str) -> bool:
    norm = asset_path.replace("\\", "/").strip().lower()
    if norm in BUILTIN_MDL_ALLOWLIST:
        return True
    base = norm.rsplit("/", 1)[-1]
    if base in BUILTIN_MDL_ALLOWLIST and not norm.startswith((".", "/")):
        return True
    if norm.startswith("mdl::"):
        return True
    return False


# =============================================================================
# MDL Parsing, Variant Pruning & Path Rewriting
# =============================================================================

_MDL_TEX_RE = re.compile(r'(texture_2d\s*\(\s*")([^"]+)(")')
_MDL_EXPORT_MAT_RE = re.compile(r"\bexport\s+material\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def extract_mdl_texture_refs(mdl_text: str) -> list[str]:
    """Return all texture path strings referenced via `texture_2d("...")` in an MDL file."""
    return [m.group(2) for m in _MDL_TEX_RE.finditer(mdl_text)]


def rewrite_mdl_texture_refs(mdl_text: str, rel_remap: dict[str, str]) -> tuple[str, int]:
    """Rewrite `texture_2d("old")` paths inside an MDL file according to `rel_remap`."""
    count = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal count
        old = match.group(2)
        if old in rel_remap:
            count += 1
            return f"{match.group(1)}{rel_remap[old]}{match.group(3)}"
        return match.group(0)

    return _MDL_TEX_RE.sub(_sub, mdl_text), count


def _find_mdl_export_material_spans(mdl_text: str) -> list[tuple[str, int, int]]:
    """Locate `(material_name, start_idx, end_idx)` for every top-level `export material` block.

    Handles nested parentheses, braces, brackets, string literals, and `//` or `/* */` comments.
    """
    n = len(mdl_text)
    spans: list[tuple[str, int, int]] = []
    # Strip comments/strings mask to avoid false matches inside block comments
    in_line_comment = False
    in_block_comment = False
    in_str = False
    escaped = False
    code_mask = bytearray(n)
    i = 0
    while i < n:
        ch = mdl_text[i]
        nxt = mdl_text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        code_mask[i] = 1
        i += 1

    for m in _MDL_EXPORT_MAT_RE.finditer(mdl_text):
        start = m.start()
        if not code_mask[start]:
            continue
        name = m.group(1)
        # Scan forward from match start until top-level semicolon `;` (outside (), [], {})
        depth_paren = 0
        depth_brace = 0
        depth_brack = 0
        j = start
        end = -1
        while j < n:
            if code_mask[j]:
                ch = mdl_text[j]
                if ch == "(":
                    depth_paren += 1
                elif ch == ")":
                    depth_paren = max(0, depth_paren - 1)
                elif ch == "{":
                    depth_brace += 1
                elif ch == "}":
                    depth_brace = max(0, depth_brace - 1)
                elif ch == "[":
                    depth_brack += 1
                elif ch == "]":
                    depth_brack = max(0, depth_brack - 1)
                elif ch == ";" and depth_paren == 0 and depth_brace == 0 and depth_brack == 0:
                    end = j + 1
                    break
            j += 1
        if end > start:
            spans.append((name, start, end))
    return spans


def prune_mdl_unused_variants(mdl_text: str, active_subids: set[str]) -> tuple[str, list[str]]:
    """Prune unused `export material <Name>` blocks from a multi-variant MDL library file.

    Keeps every active material and any base/helper `export material` invoked by kept materials.
    If a kept base helper has default `texture_2d(...)` parameters that are overridden by all
    kept callers, rewrites those base defaults to match the active caller's texture paths so
    unused default pattern textures are no longer referenced by the module.
    """
    if not active_subids:
        return mdl_text, []
    spans = _find_mdl_export_material_spans(mdl_text)
    if len(spans) <= 1:
        return mdl_text, []

    name_to_span = {name: (s, e) for name, s, e in spans}
    if not any(sub in name_to_span for sub in active_subids):
        return mdl_text, []

    # Transitive closure: keep any export material called inside the body of a kept material
    kept: set[str] = {sub for sub in active_subids if sub in name_to_span}
    queue = list(kept)
    while queue:
        cur = queue.pop()
        s, e = name_to_span[cur]
        body = mdl_text[s:e]
        for cand in name_to_span:
            if cand != cur and cand not in kept:
                if re.search(rf"\b{re.escape(cand)}\s*\(", body):
                    kept.add(cand)
                    queue.append(cand)

    pruned_names = [name for name, _, _ in spans if name not in kept]
    if not pruned_names:
        return mdl_text, []

    # Collect parameter -> texture_2d path overrides from directly active variant materials
    # e.g., `tex_lin_tiles_normal: texture_2d("../textures/.../cubes_norm.png", ...)`
    param_override_re = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*texture_2d\s*\(\s*"([^"]+)"')
    active_param_tex: dict[str, str] = {}
    for sub in active_subids:
        if sub in name_to_span:
            s, e = name_to_span[sub]
            for pm in param_override_re.finditer(mdl_text[s:e]):
                active_param_tex.setdefault(pm.group(1), pm.group(2))

    # Reconstruct MDL text removing pruned spans, and rewriting overridden defaults in helper-only materials
    pieces: list[str] = []
    cursor = 0
    for name, s, e in spans:
        pieces.append(mdl_text[cursor:s])
        if name in kept:
            block = mdl_text[s:e]
            # If this block is only kept as a helper (not directly referenced by USD),
            # rewrite its unused default parameter texture paths to active caller paths.
            if name not in active_subids and active_param_tex:
                for pname, active_path in active_param_tex.items():
                    pat = re.compile(rf'(\b{re.escape(pname)}\s*=\s*texture_2d\s*\(\s*")([^"]+)(")')
                    block = pat.sub(rf"\g<1>{active_path}\g<3>", block)
            pieces.append(block)
        cursor = e
    pieces.append(mdl_text[cursor:])
    return "".join(pieces), pruned_names


# =============================================================================
# Texture Semantic Classification & Channel-Safe Optimization
# =============================================================================


def classify_texture_role(tex_rel_path: str, input_names: set[str] | None = None) -> str:
    """Classify texture into 'normal', 'orm_packed', 'gray', or 'albedo'."""
    names = {n.lower() for n in (input_names or set())}
    fname = Path(tex_rel_path).name.lower()
    stem = Path(tex_rel_path).stem.lower()

    # Normal maps — highest priority, NEVER JPEG
    if any(k in n for n in names for k in ("normal", "bump", "norm")) or re.search(
        r"(^|[_\-.])(normal|norm|nrm|bump|ddna)($|[_\-.])", stem
    ):
        return "normal"

    # Packed multi-channel linear maps (ORM, edgewear/gaps, id/offset/rotation)
    if any("orm" in n for n in names) or re.search(
        r"(^|[_\-.])(orm|arm|rma|mra|r_.*_g_.*_b_|edgewear|gaps|dents)($|[_\-.])", stem
    ):
        return "orm_packed"

    # Single-channel grayscale material maps
    if any(
        k in n
        for n in names
        for k in ("rough", "metal", "ao", "occlu", "opacity", "alpha", "height", "displace", "specular", "gloss")
    ) or re.search(
        r"(^|[_\-.])(rough|roughness|metal|metallic|ao|occlusion|opacity|alpha|mask|height|disp|gloss)($|[_\-.])",
        stem,
    ):
        return "gray"

    # Default: color / albedo / diffuse / emissive / decal
    _ = fname
    return "albedo"


def _has_meaningful_alpha(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA", "PA"):
        return False
    alpha = img.getchannel("A")
    lo, _hi = alpha.getextrema()
    return int(lo) < 252


def _is_effectively_grayscale(img: Image.Image) -> bool:
    if img.mode in ("L", "1", "I", "I;16", "F"):
        return True
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.int16)
    diff_rg = int(np.max(np.abs(arr[:, :, 0] - arr[:, :, 1])))
    diff_rb = int(np.max(np.abs(arr[:, :, 0] - arr[:, :, 2])))
    return max(diff_rg, diff_rb) <= 2


def _to_8bit_pil(img: Image.Image) -> Image.Image:
    """Safely convert 16-bit/float PIL images to 8-bit without clipping to black/white."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 255.0:
            arr = np.clip(arr / 257.0, 0.0, 255.0)
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    if img.mode == "F":
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() <= 1.0 + 1e-3:
            arr = arr * 255.0
        return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="L")
    return img


def _resize_preserving_straight_alpha(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize PIL image without premultiplying RGB by Alpha.

    PIL's default `Image.resize()` on RGBA/LA premultiplies RGB by Alpha, turning RGB=(255,255,255), A=0
    pixels pitch black (catastrophic for glTF/USD `alpha_mode=OPAQUE` textures and decal borders).
    """
    if img.mode == "RGBA":
        rgb = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        alpha = img.getchannel("A").resize(size, Image.Resampling.LANCZOS)
        out = rgb.convert("RGBA")
        out.putalpha(alpha)
        return out
    if img.mode == "LA":
        lum = img.getchannel("L").resize(size, Image.Resampling.LANCZOS)
        alpha = img.getchannel("A").resize(size, Image.Resampling.LANCZOS)
        return Image.merge("LA", (lum, alpha))
    return img.resize(size, Image.Resampling.LANCZOS)


def _png_save_kwargs(width: int, height: int, orig_w: int, orig_h: int, fast_png: bool) -> dict[str, Any]:
    """Return Pillow PNG save kwargs; `--fast-png` uses compress_level=4 (no optimize=True) for >2048px PNGs."""
    if fast_png and (max(orig_w, orig_h) > 2048 or max(width, height) >= 2048):
        return {"format": "PNG", "optimize": False, "compress_level": 4}
    return {"format": "PNG", "optimize": True, "compress_level": 6}


def optimize_texture_file(
    src_path: Path,
    role: str,
    max_res: int,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    fast_png: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Optimize a texture image in-place (possibly changing extension `.png` -> `.jpg`).

    Returns `(final_path, stats_dict)`. Guarantees we never inflate file size when no
    downsampling occurred, and NEVER converts normal maps to JPEG.
    """
    orig_size = src_path.stat().st_size
    with Image.open(src_path) as raw_img:
        raw_img.load()
        orig_w, orig_h = raw_img.size
        orig_mode = raw_img.mode
        img = _to_8bit_pil(raw_img)

    resized = False
    if max(orig_w, orig_h) > max_res:
        scale = max_res / float(max(orig_w, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        img = _resize_preserving_straight_alpha(img, (new_w, new_h))
        resized = True
    else:
        new_w, new_h = orig_w, orig_h

    src_ext = src_path.suffix.lower()
    final_path = src_path
    png_kw = _png_save_kwargs(new_w, new_h, orig_w, orig_h, fast_png)

    if role == "normal":
        # Normal maps: ALWAYS 8-bit RGB PNG, never JPEG
        out_img = img.convert("RGB")
        # Gently re-normalize downsampled tangent normals so unit length is preserved
        if resized:
            arr = np.asarray(out_img, dtype=np.float32) / 127.5 - 1.0
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            valid = norms > 1e-4
            arr = np.where(valid, arr / np.where(valid, norms, 1.0), np.array([0.0, 0.0, 1.0], dtype=np.float32))
            out_img = Image.fromarray(np.clip((arr * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
        target_path = src_path if src_ext in (".png", ".jpg", ".jpeg") else src_path.with_suffix(".png")
        # If source was already JPEG normal (some NVIDIA vMaterials ship .jpg normals), keep PNG only if not larger
        if src_ext in (".jpg", ".jpeg"):
            tmp_jpg = src_path.with_suffix(".tmp_opt.jpg")
            out_img.save(tmp_jpg, format="JPEG", quality=max(jpeg_quality, 92), optimize=True, subsampling=0)
            if resized or tmp_jpg.stat().st_size < orig_size:
                os.replace(tmp_jpg, src_path)
            else:
                tmp_jpg.unlink(missing_ok=True)
            final_path = src_path
        else:
            tmp_png = src_path.with_suffix(".tmp_opt.png")
            out_img.save(tmp_png, **png_kw)
            if resized or tmp_png.stat().st_size < orig_size:
                os.replace(tmp_png, target_path)
                if target_path != src_path:
                    src_path.unlink(missing_ok=True)
                final_path = target_path
            else:
                tmp_png.unlink(missing_ok=True)
                final_path = src_path

    elif role == "gray":
        if _is_effectively_grayscale(img):
            out_img = img.convert("L")
        else:
            # Misnamed packed RGB map (e.g., ORM stored under roughness name) -> preserve RGB!
            out_img = img.convert("RGB")
            role = "orm_packed"
        if src_ext in (".jpg", ".jpeg") and not resized:
            # Already small JPEG; test if L-PNG is smaller, else keep JPEG
            tmp_png = src_path.with_suffix(".tmp_opt.png")
            out_img.save(tmp_png, **png_kw)
            if tmp_png.stat().st_size < orig_size:
                target_path = src_path.with_suffix(".png")
                os.replace(tmp_png, target_path)
                src_path.unlink(missing_ok=True)
                final_path = target_path
            else:
                tmp_png.unlink(missing_ok=True)
                final_path = src_path
        else:
            target_path = src_path.with_suffix(".png")
            tmp_png = src_path.with_suffix(".tmp_opt.png")
            out_img.save(tmp_png, **png_kw)
            if resized or tmp_png.stat().st_size < orig_size or target_path != src_path:
                os.replace(tmp_png, target_path)
                if target_path != src_path:
                    src_path.unlink(missing_ok=True)
                final_path = target_path
            else:
                tmp_png.unlink(missing_ok=True)
                final_path = src_path

    elif role == "orm_packed":
        out_img = img.convert("RGB")
        if src_ext in (".jpg", ".jpeg"):
            tmp_jpg = src_path.with_suffix(".tmp_opt.jpg")
            out_img.save(tmp_jpg, format="JPEG", quality=max(jpeg_quality, 90), optimize=True, subsampling=0)
            if resized or tmp_jpg.stat().st_size < orig_size:
                os.replace(tmp_jpg, src_path)
            else:
                tmp_jpg.unlink(missing_ok=True)
            final_path = src_path
        else:
            target_path = src_path.with_suffix(".png")
            tmp_png = src_path.with_suffix(".tmp_opt.png")
            out_img.save(tmp_png, **png_kw)
            if resized or tmp_png.stat().st_size < orig_size:
                os.replace(tmp_png, target_path)
                if target_path != src_path:
                    src_path.unlink(missing_ok=True)
                final_path = target_path
            else:
                tmp_png.unlink(missing_ok=True)
                final_path = src_path

    else:
        # Albedo / BaseColor / Emissive / Decal
        has_alpha = _has_meaningful_alpha(img)
        if has_alpha:
            out_img = img.convert("RGBA")
            target_path = src_path.with_suffix(".png")
            tmp_png = src_path.with_suffix(".tmp_opt.png")
            out_img.save(tmp_png, **png_kw)
            if resized or tmp_png.stat().st_size < orig_size:
                os.replace(tmp_png, target_path)
                if target_path != src_path:
                    src_path.unlink(missing_ok=True)
                final_path = target_path
            else:
                tmp_png.unlink(missing_ok=True)
                final_path = src_path
        else:
            out_img = img.convert("RGB")
            tmp_jpg = src_path.with_suffix(".tmp_opt.jpg")
            out_img.save(tmp_jpg, format="JPEG", quality=jpeg_quality, optimize=True)
            jpg_size = tmp_jpg.stat().st_size
            target_jpg = src_path.with_suffix(".jpg")
            # Avoid colliding with a distinct existing .jpg file
            if target_jpg != src_path and target_jpg.exists():
                target_jpg = src_path.with_name(f"{src_path.stem}_opt.jpg")
            if resized or jpg_size < orig_size:
                # If resized, check whether optimized PNG would actually be smaller (e.g., flat solid color)
                if src_ext == ".png" and jpg_size > 16384:
                    os.replace(tmp_jpg, target_jpg)
                    if target_jpg != src_path:
                        src_path.unlink(missing_ok=True)
                    final_path = target_jpg
                elif src_ext == ".png":
                    tmp_png = src_path.with_suffix(".tmp_opt.png")
                    out_img.save(tmp_png, **png_kw)
                    if tmp_png.stat().st_size <= jpg_size:
                        tmp_jpg.unlink(missing_ok=True)
                        if resized or tmp_png.stat().st_size < orig_size:
                            os.replace(tmp_png, src_path)
                        else:
                            tmp_png.unlink(missing_ok=True)
                        final_path = src_path
                    else:
                        tmp_png.unlink(missing_ok=True)
                        os.replace(tmp_jpg, target_jpg)
                        src_path.unlink(missing_ok=True)
                        final_path = target_jpg
                else:
                    os.replace(tmp_jpg, target_jpg)
                    if target_jpg != src_path:
                        src_path.unlink(missing_ok=True)
                    final_path = target_jpg
            else:
                tmp_jpg.unlink(missing_ok=True)
                final_path = src_path

    new_size = final_path.stat().st_size
    return final_path, {
        "orig_name": src_path.name,
        "new_name": final_path.name,
        "role": role,
        "orig_res": [orig_w, orig_h],
        "new_res": [new_w, new_h],
        "orig_mode": orig_mode,
        "orig_bytes": orig_size,
        "new_bytes": new_size,
    }


# =============================================================================
# USD Layer Dependency Analysis, Unbound Material Pruning & Path Rewriting
# =============================================================================


def _resolve_rel_asset_path(layer_dir: Path, raw_path: str, work_root: Path) -> Path | None:
    if not raw_path or is_builtin_mdl(raw_path):
        return None
    if raw_path.startswith(("http://", "https://", "omniverse://")):
        return None
    clean = raw_path.split("?", 1)[0]
    cand = (layer_dir / clean).resolve()
    try:
        cand.relative_to(work_root.resolve())
    except ValueError:
        return None
    return cand if cand.is_file() else None


def _rel_posix(from_dir: Path, target: Path) -> str:
    rel = os.path.relpath(target.resolve(), from_dir.resolve()).replace("\\", "/")
    if not rel.startswith((".", "/")):
        rel = "./" + rel
    return rel


def _collect_bound_material_paths(stage) -> set[str]:
    """Return Sdf.Path strings of all Materials bound to renderable prims, prototypes, or physics colliders."""
    bound: set[str] = set()
    all_prims = list(stage.Traverse())
    for proto in stage.GetPrototypes():
        all_prims.extend(Usd.PrimRange(proto))
    for prim in all_prims:
        # Always collect physics material bindings (e.g. friction/restitution on collision prims)
        if prim.HasAPI(UsdShade.MaterialBindingAPI):
            mb = UsdShade.MaterialBindingAPI(prim)
            for purpose in (UsdShade.Tokens.allPurpose, "physics"):
                mat, _ = mb.ComputeBoundMaterial(materialPurpose=purpose)
                if mat and mat.GetPrim().IsValid():
                    bound.add(str(mat.GetPath()))
                direct = mb.GetDirectBinding(materialPurpose=purpose).GetMaterial()
                if direct and direct.GetPrim().IsValid():
                    bound.add(str(direct.GetPath()))
                for cb in mb.GetCollectionBindings(materialPurpose=purpose):
                    cmat = cb.GetMaterial()
                    if cmat and cmat.GetPrim().IsValid():
                        bound.add(str(cmat.GetPath()))
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset) or prim.IsA(UsdGeom.Gprim):
            # Ignore visual bindings on strictly non-rendered guide/invisible collision-only meshes
            if prim.IsA(UsdGeom.Imageable):
                img = UsdGeom.Imageable(prim)
                purpose = img.GetPurposeAttr().Get()
                vis = img.GetVisibilityAttr().Get()
                if purpose == UsdGeom.Tokens.guide or vis == UsdGeom.Tokens.invisible:
                    continue
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if mat and mat.GetPrim().IsValid():
                bound.add(str(mat.GetPath()))
    return bound


def _prune_unbound_materials_in_stage(stage, root_layer) -> list[str]:
    """Remove completely unbound visual UsdShade.Material prims authored in the editable root layer.

    Never prunes physics materials (`UsdPhysics.MaterialAPI` / `PhysxMaterialAPI`).
    """
    bound = _collect_bound_material_paths(stage)
    if not bound:
        # Safety: if stage has no recognized bindings at all (e.g. collection bindings), do not prune!
        return []
    to_remove: list[str] = []
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Material):
            # Hard safety: NEVER prune physics materials (friction/restitution)
            if prim.HasAPI(UsdPhysics.MaterialAPI) or any(
                "PhysicsMaterial" in s or "PhysxMaterial" in s for s in _prim_schema_names(prim)
            ):
                continue
            pstr = str(prim.GetPath())
            if pstr not in bound and root_layer.GetPrimAtPath(prim.GetPath()) is not None:
                to_remove.append(pstr)
    removed: list[str] = []
    for pstr in to_remove:
        spec = root_layer.GetPrimAtPath(Sdf.Path(pstr))
        if spec is not None and spec.nameParent is not None:
            del spec.nameParent.nameChildren[spec.name]
            removed.append(pstr)
    if removed:
        root_layer.Save()
    return removed


def _collect_usd_layer_tree(
    root_usd: Path, work_root: Path
) -> tuple[list[Path], dict[Path, set[str]], dict[Path, set[str]]]:
    """Traverse reachable USD layers starting at `root_usd`.

    Returns:
      - `usd_layers`: ordered list of local USD layer file paths
      - `tex_inputs`: `{abs_tex_path: set_of_shader_input_names}`
      - `mdl_subids`: `{abs_mdl_path: set_of_active_subidentifiers}`
    """
    visited_layers: list[Path] = []
    seen_layers: set[Path] = set()
    tex_inputs: dict[Path, set[str]] = {}
    mdl_subids: dict[Path, set[str]] = {}

    def _visit_layer(layer_path: Path) -> None:
        rpath = layer_path.resolve()
        if rpath in seen_layers or not rpath.is_file():
            return
        seen_layers.add(rpath)
        visited_layers.append(rpath)
        layer = Sdf.Layer.FindOrOpen(str(rpath))
        if layer is None:
            return
        ldir = rpath.parent

        # Sublayers
        for sub in list(layer.subLayerPaths):
            child = _resolve_rel_asset_path(ldir, sub, work_root)
            if child is not None and child.suffix.lower() in USD_EXTS:
                _visit_layer(child)

        # Traverse prim specs for references, payloads, and asset-path attributes
        def _visit_prim(pspec) -> None:
            for ref in pspec.referenceList.GetAddedOrExplicitItems():
                if ref.assetPath:
                    child = _resolve_rel_asset_path(ldir, ref.assetPath, work_root)
                    if child is not None and child.suffix.lower() in USD_EXTS:
                        _visit_layer(child)
            for pay in pspec.payloadList.GetAddedOrExplicitItems():
                if pay.assetPath:
                    child = _resolve_rel_asset_path(ldir, pay.assetPath, work_root)
                    if child is not None and child.suffix.lower() in USD_EXTS:
                        _visit_layer(child)

            sub_id_prop = pspec.properties.get("info:mdl:sourceAsset:subIdentifier")
            sub_id_val = str(sub_id_prop.default) if (sub_id_prop is not None and sub_id_prop.default) else ""

            for prop in pspec.properties:
                if not isinstance(prop, Sdf.AttributeSpec):
                    continue
                val = prop.default
                if isinstance(val, Sdf.AssetPath) and val.path:
                    resolved = _resolve_rel_asset_path(ldir, val.path, work_root)
                    if resolved is None:
                        continue
                    ext = resolved.suffix.lower()
                    if ext == ".mdl":
                        mdl_subids.setdefault(resolved, set())
                        if sub_id_val:
                            mdl_subids[resolved].add(sub_id_val)
                    elif ext in IMAGE_EXTS:
                        hints = tex_inputs.setdefault(resolved, set())
                        hints.add(prop.name)
                        if pspec.name:
                            hints.add(pspec.name)
                    elif ext in USD_EXTS:
                        _visit_layer(resolved)
                elif isinstance(val, Sdf.AssetPathArray):
                    for item in val:
                        if item and item.path:
                            resolved = _resolve_rel_asset_path(ldir, item.path, work_root)
                            if resolved is not None and resolved.suffix.lower() in IMAGE_EXTS:
                                hints = tex_inputs.setdefault(resolved, set())
                                hints.add(prop.name)
                                if pspec.name:
                                    hints.add(pspec.name)

            for child_spec in pspec.nameChildren:
                _visit_prim(child_spec)

        for root_prim in layer.rootPrims:
            _visit_prim(root_prim)

    _visit_layer(root_usd)
    return visited_layers, tex_inputs, mdl_subids


def _rewrite_usd_layer_asset_paths(layer_path: Path, abs_remap: dict[Path, Path], work_root: Path) -> int:
    """Rewrite all Sdf.AssetPath references inside `layer_path` according to `abs_remap`."""
    if not abs_remap:
        return 0
    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    if layer is None:
        return 0
    ldir = layer_path.parent
    changed = 0

    def _remap_str(raw: str) -> str:
        nonlocal changed
        if not raw or is_builtin_mdl(raw):
            return raw
        resolved = _resolve_rel_asset_path(ldir, raw, work_root)
        # Note: original file may already have been renamed/deleted; also match by unresolved normpath
        if resolved is None:
            cand = (ldir / raw.split("?", 1)[0]).resolve()
            if cand in abs_remap:
                resolved = cand
        if resolved is not None and resolved in abs_remap:
            new_target = abs_remap[resolved]
            new_rel = _rel_posix(ldir, new_target)
            if new_rel != raw:
                changed += 1
                return new_rel
        return raw

    UsdUtils.ModifyAssetPaths(layer, _remap_str)
    if changed > 0:
        layer.Save()
    return changed


def _compact_or_convert_layer_to_usdc(layer_path: Path, *, force_reexport: bool = False) -> Path:
    """Losslessly write a clean, compacted binary Crate layer (`.usd` in-place, `.usda` -> `.usdc`).

    When ``force_reexport=True``, even existing Crate `.usd`/`.usdc` layers are re-exported to
    reclaim dead append-only blocks left behind by ``Sdf.Layer.Save()`` after geometry or
    material edits.
    """
    if not layer_path.is_file():
        return layer_path
    ext = layer_path.suffix.lower()
    if ext not in (".usd", ".usda", ".usdc"):
        return layer_path
    hdr = layer_path.read_bytes()[:16]
    is_crate = hdr.startswith(b"PXR-USDC")
    if is_crate and not force_reexport:
        return layer_path
    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    if layer is None:
        return layer_path
    target = layer_path.with_suffix(".usdc") if ext == ".usda" else layer_path
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.usdc")
    try:
        layer.Export(str(tmp), args={"format": "usdc"})
        os.replace(tmp, target)
        if target != layer_path:
            layer_path.unlink(missing_ok=True)
        return target
    except Exception:
        tmp.unlink(missing_ok=True)
        return layer_path


def _copy_writable(src: Path, dst: Path) -> None:
    """Copy file to `dst` safely even when `src` or an existing `dst` has read-only (0444) permissions."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            os.chmod(dst, 0o644)
        except OSError:
            pass
        dst.unlink(missing_ok=True)
    shutil.copyfile(src, dst)
    try:
        os.chmod(dst, 0o644)
    except OSError:
        pass


def verify_zero_unresolved_dependencies(usd_path: Path) -> list[str]:
    """Return any unresolved non-builtin local dependencies for `usd_path`."""
    _require_pxr()
    _layers, _assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd_path)))
    bad: list[str] = []
    for item in unresolved:
        s = str(item)
        if not is_builtin_mdl(s):
            bad.append(s)

    # Also verify all texture_2d("...") paths inside bundled/local .mdl files
    if usd_path.suffix.lower() == ".usdz":
        with zipfile.ZipFile(usd_path, "r") as zf:
            names = {info.filename.replace("\\", "/") for info in zf.infolist()}
            for info in zf.infolist():
                if info.filename.lower().endswith(".mdl"):
                    txt = zf.read(info.filename).decode("utf-8", errors="replace")
                    mdir = Path(info.filename).parent
                    for ref in extract_mdl_texture_refs(txt):
                        norm = os.path.normpath(str(mdir / ref)).replace("\\", "/").lstrip("./")
                        if norm not in names:
                            bad.append(f"{info.filename} -> {ref}")
    else:
        root_dir = usd_path.parent
        for mdl_p in root_dir.rglob("*.mdl"):
            txt = mdl_p.read_text(encoding="utf-8", errors="replace")
            for ref in extract_mdl_texture_refs(txt):
                cand = (mdl_p.parent / ref).resolve()
                if not cand.is_file():
                    bad.append(f"{mdl_p.relative_to(root_dir)} -> {ref}")
    return bad


# =============================================================================
# Tier 2: Mesh Decimation, Subset Preservation, UV Transfer & Normal/AO Baking
# =============================================================================


def _triangulate_usd_mesh(
    points: np.ndarray,
    fvc: np.ndarray,
    fvi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fan-triangulate polygon mesh.

    Returns:
      - `tris`: `(M, 3)` int32 vertex indices
      - `tri_to_orig_face`: `(M,)` int32 original polygon face index
      - `tri_fv_indices`: `(M, 3)` int32 original faceVarying corner indices
    """
    if len(fvc) == 0:
        return np.zeros((0, 3), dtype=np.int32), np.zeros((0,), dtype=np.int32), np.zeros((0, 3), dtype=np.int32)
    if int(fvc.min()) == 3 and int(fvc.max()) == 3:
        n_f = len(fvc)
        tris = fvi.reshape(n_f, 3).astype(np.int32, copy=False)
        tri_to_orig = np.arange(n_f, dtype=np.int32)
        fv_idx = np.arange(n_f * 3, dtype=np.int32).reshape(n_f, 3)
        return tris, tri_to_orig, fv_idx

    tri_list: list[tuple[int, int, int]] = []
    face_map: list[int] = []
    fv_list: list[tuple[int, int, int]] = []
    cursor = 0
    for fi, cnt in enumerate(fvc.tolist()):
        if cnt >= 3:
            v0 = int(fvi[cursor])
            for k in range(1, cnt - 1):
                tri_list.append((v0, int(fvi[cursor + k]), int(fvi[cursor + k + 1])))
                face_map.append(fi)
                fv_list.append((cursor, cursor + k, cursor + k + 1))
        cursor += cnt
    if not tri_list:
        return np.zeros((0, 3), dtype=np.int32), np.zeros((0,), dtype=np.int32), np.zeros((0, 3), dtype=np.int32)
    return (
        np.asarray(tri_list, dtype=np.int32),
        np.asarray(face_map, dtype=np.int32),
        np.asarray(fv_list, dtype=np.int32),
    )


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth per-vertex normals."""
    vnorm = np.zeros_like(verts, dtype=np.float64)
    if len(tris) == 0:
        return vnorm.astype(np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(vnorm, tris[:, 0], fn)
    np.add.at(vnorm, tris[:, 1], fn)
    np.add.at(vnorm, tris[:, 2], fn)
    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
    valid = lens > 1e-12
    vnorm = np.where(valid, vnorm / np.where(valid, lens, 1.0), np.array([0.0, 0.0, 1.0]))
    return vnorm.astype(np.float32)


def _decimate_triangles(
    verts: np.ndarray,
    tris: np.ndarray,
    target_tris: int,
    *,
    boundary_weight: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimate `(verts, tris)` toward `target_tris` preserving boundaries.

    Uses Open3D Garland-Heckbert QEM when available; falls back to deterministic
    voxel-grid vertex clustering in pure NumPy when Open3D is unavailable.
    """
    if len(tris) <= target_tris or len(tris) <= 4:
        return verts.astype(np.float32, copy=True), tris.astype(np.int32, copy=True)

    if o3d is not None:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(tris.astype(np.int32))
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        if len(mesh.triangles) > target_tris:
            mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=int(max(4, target_tris)),
                boundary_weight=float(boundary_weight),
            )
            mesh.remove_degenerate_triangles()
            mesh.remove_unreferenced_vertices()
        v_out = np.asarray(mesh.vertices, dtype=np.float32)
        f_out = np.asarray(mesh.triangles, dtype=np.int32)
        if len(f_out) > 0:
            return v_out, f_out
        return verts.astype(np.float32, copy=True), tris.astype(np.int32, copy=True)

    # Pure-NumPy fallback: deterministic spatial voxel vertex clustering
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    ratio = max(1e-4, float(target_tris) / float(len(tris)))
    # Choose grid resolution proportional to sqrt(ratio) on surface
    n_cells = max(4, int(round(math.sqrt(max(4.0, float(target_tris)) / 2.0))))
    voxel = float(np.max(span)) / float(n_cells)
    for _ in range(8):
        keys = np.floor((verts - vmin) / max(voxel, 1e-9)).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        n_v = int(inv.max()) + 1
        new_v = np.zeros((n_v, 3), dtype=np.float64)
        counts = np.bincount(inv, minlength=n_v).astype(np.float64)
        for ax in range(3):
            new_v[:, ax] = np.bincount(inv, weights=verts[:, ax], minlength=n_v) / np.maximum(counts, 1.0)
        new_f = inv[tris]
        valid = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 0] != new_f[:, 2])
        new_f = new_f[valid]
        if len(new_f) == 0:
            voxel *= 0.5
            continue
        if len(new_f) <= int(target_tris * 1.5) or ratio > 0.7:
            # Compact unused vertices
            used, remap = np.unique(new_f.reshape(-1), return_inverse=True)
            return new_v[used].astype(np.float32), remap.reshape(-1, 3).astype(np.int32)
        voxel *= 1.35
    return verts.astype(np.float32, copy=True), tris.astype(np.int32, copy=True)


def _sample_surface_points(verts: np.ndarray, tris: np.ndarray, n_samples: int = 8000, seed: int = 42) -> np.ndarray:
    """Area-weighted uniform surface point sampling (deterministic)."""
    if len(tris) == 0:
        return verts[:1].astype(np.float64)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = float(areas.sum())
    if total <= 1e-15:
        return verts[: min(n_samples, len(verts))].astype(np.float64)
    probs = areas / total
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tris), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    return (1.0 - r1) * v0[idx] + (r1 * (1.0 - r2)) * v1[idx] + (r1 * r2) * v2[idx]


def compute_surface_deviation(
    v_orig: np.ndarray,
    f_orig: np.ndarray,
    v_opt: np.ndarray,
    f_opt: np.ndarray,
    *,
    n_samples: int = 8000,
) -> tuple[float, float]:
    """Compute symmetric `(hausdorff_ratio, p99_ratio)` normalized by original bbox diagonal."""
    diag = float(np.linalg.norm(v_orig.max(axis=0) - v_orig.min(axis=0)))
    if diag <= 1e-9 or len(f_opt) == 0:
        return 0.0, 0.0
    p_orig = _sample_surface_points(v_orig, f_orig, n_samples=n_samples, seed=42)
    p_opt = _sample_surface_points(v_opt, f_opt, n_samples=n_samples, seed=43)

    if o3d is not None:
        try:
            scene_orig = o3d.t.geometry.RaycastingScene()
            scene_orig.add_triangles(
                o3d.core.Tensor(v_orig.astype(np.float32)),
                o3d.core.Tensor(f_orig.astype(np.uint32)),
            )
            d_opt_to_orig = scene_orig.compute_distance(o3d.core.Tensor(p_opt.astype(np.float32))).numpy()

            scene_opt = o3d.t.geometry.RaycastingScene()
            scene_opt.add_triangles(
                o3d.core.Tensor(v_opt.astype(np.float32)),
                o3d.core.Tensor(f_opt.astype(np.uint32)),
            )
            d_orig_to_opt = scene_opt.compute_distance(o3d.core.Tensor(p_orig.astype(np.float32))).numpy()
            d_all = np.concatenate([d_opt_to_orig, d_orig_to_opt])
            return float(np.max(d_all) / diag), float(np.percentile(d_all, 99.0) / diag)
        except Exception:
            pass

    d1, _ = cKDTree(p_orig).query(p_opt, k=1)
    d2, _ = cKDTree(p_opt).query(p_orig, k=1)
    d_all = np.concatenate([d1, d2])
    return float(np.max(d_all) / diag), float(np.percentile(d_all, 99.0) / diag)


def _transfer_uvs_nearest_surface(
    v_orig: np.ndarray,
    f_orig: np.ndarray,
    uv_orig_fv: np.ndarray,  # (len(f_orig), 3, 2)
    v_opt: np.ndarray,
    f_opt: np.ndarray,
) -> np.ndarray:
    """Transfer faceVarying UVs from original mesh to decimated mesh via closest-surface projection.

    Returns `(len(f_opt) * 3, 2)` float32 faceVarying UV array.
    """
    n_opt_f = len(f_opt)
    if n_opt_f == 0:
        return np.zeros((0, 2), dtype=np.float32)

    # Query per-corner positions slightly biased toward face centroid so UV seam boundaries pick the right island
    tri_v = v_opt[f_opt]  # (F, 3, 3)
    centroids = tri_v.mean(axis=1, keepdims=True)
    query_pts = (0.98 * tri_v + 0.02 * centroids).reshape(-1, 3).astype(np.float32)

    if o3d is not None:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(v_orig.astype(np.float32)),
            o3d.core.Tensor(f_orig.astype(np.uint32)),
        )
        ans = scene.compute_closest_points(o3d.core.Tensor(query_pts))
        prim_ids = ans["primitive_ids"].numpy().astype(np.int64)
        bary_uv = ans["primitive_uvs"].numpy().astype(np.float32)
        prim_ids = np.clip(prim_ids, 0, len(f_orig) - 1)
        u = bary_uv[:, 0:1]
        v = bary_uv[:, 1:2]
        w = 1.0 - u - v
        uv_tri = uv_orig_fv[prim_ids]  # (N, 3, 2)
        uv_out = w * uv_tri[:, 0, :] + u * uv_tri[:, 1, :] + v * uv_tri[:, 2, :]
        return uv_out.astype(np.float32)

    # SciPy KDTree fallback using original face centroids
    orig_tri_v = v_orig[f_orig]
    orig_centers = orig_tri_v.mean(axis=1)
    _, nearest_f = cKDTree(orig_centers).query(query_pts, k=1)
    # Barycentric projection onto nearest triangle
    a = orig_tri_v[nearest_f, 0]
    b = orig_tri_v[nearest_f, 1]
    c = orig_tri_v[nearest_f, 2]
    v0 = b - a
    v1 = c - a
    v2 = query_pts - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    safe = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    bv = np.clip((d11 * d20 - d01 * d21) / safe, 0.0, 1.0)
    bw = np.clip((d00 * d21 - d01 * d20) / safe, 0.0, 1.0)
    s = bv + bw
    over = s > 1.0
    bv = np.where(over, bv / np.where(over, s, 1.0), bv)
    bw = np.where(over, bw / np.where(over, s, 1.0), bw)
    bu = 1.0 - bv - bw
    uv_tri = uv_orig_fv[nearest_f]
    uv_out = bu[:, None] * uv_tri[:, 0, :] + bv[:, None] * uv_tri[:, 1, :] + bw[:, None] * uv_tri[:, 2, :]
    return uv_out.astype(np.float32)


def compute_uv_seam_stretch(
    v_orig: np.ndarray,
    f_orig: np.ndarray,
    uv_orig_fv: np.ndarray,  # (len(f_orig), 3, 2)
    v_opt: np.ndarray,
    f_opt: np.ndarray,
    uv_opt_fv: np.ndarray,  # (len(f_opt), 3, 2)
) -> dict[str, float]:
    """Detect cross-UV-island stretching introduced by decimation + barycentric UV transfer.

    Compares UV edge lengths and UV-to-3D Jacobian scale (`||d_uv|| / ||d_3d||`) of decimated
    triangles against the original mesh's UV density. Legitimate planar coarsening increases
    `d_uv` and `d_3d` proportionally (ratio ~1x), whereas collapsing across distinct UV islands
    causes both `d_uv` and `d_uv / d_3d` (and total UV area) to spike sharply.
    """
    if len(f_orig) == 0 or len(f_opt) == 0:
        return {
            "area_frac": 0.0,
            "tri_frac": 0.0,
            "delta_area_frac": 0.0,
            "delta_tri_frac": 0.0,
            "uv_area_ratio": 1.0,
            "orig_emax_p99": 0.0,
        }

    def _edge_and_area(
        pts: np.ndarray, tris: np.ndarray, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        vt = pts[tris].astype(np.float64)
        d3 = np.stack(
            [
                np.linalg.norm(vt[:, 1] - vt[:, 0], axis=1),
                np.linalg.norm(vt[:, 2] - vt[:, 1], axis=1),
                np.linalg.norm(vt[:, 0] - vt[:, 2], axis=1),
            ],
            axis=1,
        )
        uv64 = uv.astype(np.float64)
        duv = np.stack(
            [
                np.linalg.norm(uv64[:, 1] - uv64[:, 0], axis=1),
                np.linalg.norm(uv64[:, 2] - uv64[:, 1], axis=1),
                np.linalg.norm(uv64[:, 0] - uv64[:, 2], axis=1),
            ],
            axis=1,
        )
        areas_3d = 0.5 * np.linalg.norm(np.cross(vt[:, 1] - vt[:, 0], vt[:, 2] - vt[:, 0]), axis=1)
        uv_area = float(
            (
                0.5
                * np.abs(
                    (uv64[:, 1, 0] - uv64[:, 0, 0]) * (uv64[:, 2, 1] - uv64[:, 0, 1])
                    - (uv64[:, 2, 0] - uv64[:, 0, 0]) * (uv64[:, 1, 1] - uv64[:, 0, 1])
                )
            ).sum()
        )
        return d3, duv, areas_3d, uv_area

    d3_o, duv_o, a_o, uva_o = _edge_and_area(v_orig, f_orig, uv_orig_fv)
    d3_n, duv_n, a_n, uva_n = _edge_and_area(v_opt, f_opt, uv_opt_fv)

    valid_o = d3_o > 1e-7
    scales_o = duv_o[valid_o] / d3_o[valid_o] if np.any(valid_o) else np.array([1.0], dtype=np.float64)
    s_p90 = float(np.percentile(scales_o, 90))
    s_p95 = float(np.percentile(scales_o, 95))
    orig_emax_p99 = float(np.percentile(duv_o.max(axis=1), 99))

    abs_thr = max(0.08, 2.5 * orig_emax_p99)
    ratio_thr = max(s_p95 * 3.0, s_p90 * 4.0, 1e-6)

    scales_o_all = duv_o / np.maximum(d3_o, 1e-7)
    stretched_o = ((duv_o > abs_thr) & (scales_o_all > ratio_thr)).any(axis=1)
    orig_tri_frac = float(stretched_o.mean())
    orig_area_frac = float(a_o[stretched_o].sum() / max(float(a_o.sum()), 1e-12))

    scales_n = duv_n / np.maximum(d3_n, 1e-7)
    stretched_n = ((duv_n > abs_thr) & (scales_n > ratio_thr)).any(axis=1)
    opt_tri_frac = float(stretched_n.mean())
    opt_area_frac = float(a_n[stretched_n].sum() / max(float(a_n.sum()), 1e-12))

    uv_area_ratio = float(uva_n / max(uva_o, 1e-6))
    return {
        "area_frac": opt_area_frac,
        "tri_frac": opt_tri_frac,
        "delta_area_frac": max(0.0, opt_area_frac - orig_area_frac),
        "delta_tri_frac": max(0.0, opt_tri_frac - orig_tri_frac),
        "uv_area_ratio": uv_area_ratio,
        "orig_emax_p99": orig_emax_p99,
    }


def _mesh_has_textured_material(mesh_prim) -> bool:
    """Return True if bound materials on `mesh_prim` (or its Subsets) reference textures or custom MDL.

    Returns True conservatively if the mesh has no bound materials at all (e.g. geometry-only test),
    and False only when all bound materials are provably solid-color/procedural without textures.
    """
    targets = [mesh_prim] + [c for c in mesh_prim.GetChildren() if c.IsA(UsdGeom.Subset)]
    mat_prims: list[Any] = []
    seen: set[str] = set()
    for tprim in targets:
        mat, _ = UsdShade.MaterialBindingAPI(tprim).ComputeBoundMaterial()
        if mat and mat.GetPrim().IsValid():
            mp = str(mat.GetPath())
            if mp not in seen:
                seen.add(mp)
                mat_prims.append(mat.GetPrim())
    if not mat_prims:
        return True

    for mprim in mat_prims:
        for desc in Usd.PrimRange(mprim):
            if not desc.IsA(UsdShade.Shader):
                continue
            for attr in desc.GetAttributes():
                val = attr.Get()
                if isinstance(val, Sdf.AssetPath) and val.path:
                    p = val.path.strip()
                    ext = Path(p.split("?", 1)[0]).suffix.lower()
                    if ext in IMAGE_EXTS:
                        return True
                    if ext == ".mdl" and not is_builtin_mdl(p):
                        return True
                elif isinstance(val, Sdf.AssetPathArray):
                    for item in val:
                        if item and item.path:
                            ext = Path(item.path.split("?", 1)[0]).suffix.lower()
                            if ext in IMAGE_EXTS:
                                return True
    return False


def _compute_tangent_frame(
    verts: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray,
    vnormals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-vertex orthogonalized tangent `(V, 3)` and bitangent sign `(V,)`."""
    n_v = len(verts)
    tan1 = np.zeros((n_v, 3), dtype=np.float64)
    tan2 = np.zeros((n_v, 3), dtype=np.float64)

    p0 = verts[tris[:, 0]]
    p1 = verts[tris[:, 1]]
    p2 = verts[tris[:, 2]]
    w0 = uvs[tris[:, 0]]
    w1 = uvs[tris[:, 1]]
    w2 = uvs[tris[:, 2]]

    e1 = p1 - p0
    e2 = p2 - p0
    du1 = w1[:, 0] - w0[:, 0]
    dv1 = w1[:, 1] - w0[:, 1]
    du2 = w2[:, 0] - w0[:, 0]
    dv2 = w2[:, 1] - w0[:, 1]

    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-12, 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0), 0.0)
    sdir = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tdir = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    for c in range(3):
        np.add.at(tan1, tris[:, c], sdir)
        np.add.at(tan2, tris[:, c], tdir)

    n = vnormals.astype(np.float64)
    # Gram-Schmidt orthogonalize
    t = tan1 - n * np.einsum("ij,ij->i", n, tan1)[:, None]
    t_len = np.linalg.norm(t, axis=1, keepdims=True)
    # Fallback tangent when UV degenerate
    fallback = np.where(
        np.abs(n[:, 0:1]) < 0.9,
        np.cross(n, np.array([[1.0, 0.0, 0.0]])),
        np.cross(n, np.array([[0.0, 1.0, 0.0]])),
    )
    fb_len = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = fallback / np.maximum(fb_len, 1e-12)
    t = np.where(t_len > 1e-8, t / np.maximum(t_len, 1e-8), fallback)

    hand = np.where(np.einsum("ij,ij->i", np.cross(n, t), tan2) < 0.0, -1.0, 1.0)
    return t.astype(np.float32), hand.astype(np.float32)


def _dilate_uv_islands(img_arr: np.ndarray, valid_mask: np.ndarray, iterations: int = 8) -> np.ndarray:
    """Dilate valid UV island texels outward to prevent mipmap seam artifacts."""
    out = img_arr.copy()
    mask = valid_mask.copy()
    h, w = mask.shape
    for _ in range(iterations):
        if mask.all():
            break
        # 4-connected neighbor average fill
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0, sy1 = max(0, -dy), min(h, h - dy)
            sx0, sx1 = max(0, -dx), min(w, w - dx)
            ty0, ty1 = max(0, dy), min(h, h + dy)
            tx0, tx1 = max(0, dx), min(w, w + dx)
            m = mask[sy0:sy1, sx0:sx1]
            if out.ndim == 3:
                acc[ty0:ty1, tx0:tx1] += out[sy0:sy1, sx0:sx1] * m[:, :, None]
            else:
                acc[ty0:ty1, tx0:tx1] += out[sy0:sy1, sx0:sx1] * m
            cnt[ty0:ty1, tx0:tx1] += m
        fill = (~mask) & (cnt > 0)
        if not fill.any():
            break
        if out.ndim == 3:
            out[fill] = (acc[fill] / cnt[fill, None]).astype(out.dtype)
        else:
            out[fill] = (acc[fill] / cnt[fill]).astype(out.dtype)
        mask |= fill
    return out


def bake_normal_and_ao_maps(
    v_high: np.ndarray,
    f_high: np.ndarray,
    v_low: np.ndarray,
    f_low: np.ndarray,
    uv_low: np.ndarray,
    *,
    res: int = 1024,
    bake_ao: bool = False,
    ao_samples: int = 16,
) -> tuple[Image.Image, Image.Image | None]:
    """Bake Tangent-Space Normal Map (and optional AO map) from high-poly to UV-mapped low-poly mesh.

    Uses Open3D Embree-accelerated `RaycastingScene` when available, with a SciPy KDTree fallback.
    """
    n_high_v = _compute_vertex_normals(v_high, f_high)
    n_low_v = _compute_vertex_normals(v_low, f_low)
    t_low_v, h_low_v = _compute_tangent_frame(v_low, f_low, uv_low, n_low_v)

    # Rasterize low-poly triangles in UV space (flip V: image row 0 is v=1 in USD)
    tri_id_map = np.full((res, res), -1, dtype=np.int32)
    bary_map = np.zeros((res, res, 3), dtype=np.float32)

    uv_px = np.empty_like(uv_low, dtype=np.float32)
    uv_px[:, 0] = uv_low[:, 0] * (res - 1)
    uv_px[:, 1] = (1.0 - uv_low[:, 1]) * (res - 1)

    for ti in range(len(f_low)):
        i0, i1, i2 = int(f_low[ti, 0]), int(f_low[ti, 1]), int(f_low[ti, 2])
        p0, p1, p2 = uv_px[i0], uv_px[i1], uv_px[i2]
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(res - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(res - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) * inv_d
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        sub_tid = tri_id_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_bary = bary_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_tid[inside] = ti
        sub_bary[inside, 0] = np.clip(w0[inside], 0.0, 1.0)
        sub_bary[inside, 1] = np.clip(w1[inside], 0.0, 1.0)
        sub_bary[inside, 2] = np.clip(w2[inside], 0.0, 1.0)

    valid_mask = tri_id_map >= 0
    ys, xs = np.nonzero(valid_mask)
    tids = tri_id_map[ys, xs]
    b = bary_map[ys, xs]  # (K, 3)

    f_idx = f_low[tids]
    pos_q = (b[:, 0:1] * v_low[f_idx[:, 0]] + b[:, 1:2] * v_low[f_idx[:, 1]] + b[:, 2:3] * v_low[f_idx[:, 2]]).astype(
        np.float32
    )
    n_q = (
        b[:, 0:1] * n_low_v[f_idx[:, 0]] + b[:, 1:2] * n_low_v[f_idx[:, 1]] + b[:, 2:3] * n_low_v[f_idx[:, 2]]
    ).astype(np.float32)
    n_q /= np.maximum(np.linalg.norm(n_q, axis=1, keepdims=True), 1e-8)

    t_q = (
        b[:, 0:1] * t_low_v[f_idx[:, 0]] + b[:, 1:2] * t_low_v[f_idx[:, 1]] + b[:, 2:3] * t_low_v[f_idx[:, 2]]
    ).astype(np.float32)
    t_q = t_q - n_q * np.einsum("ij,ij->i", n_q, t_q)[:, None]
    t_q /= np.maximum(np.linalg.norm(t_q, axis=1, keepdims=True), 1e-8)
    h_q = np.where(
        (b[:, 0] * h_low_v[f_idx[:, 0]] + b[:, 1] * h_low_v[f_idx[:, 1]] + b[:, 2] * h_low_v[f_idx[:, 2]]) < 0,
        -1.0,
        1.0,
    ).astype(np.float32)
    b_q = np.cross(n_q, t_q) * h_q[:, None]

    # Sample high-poly smooth normals via closest-point / raycast
    if len(pos_q) == 0:
        flat = np.full((res, res, 3), [128, 128, 255], dtype=np.uint8)
        ao_img = Image.fromarray(np.full((res, res), 255, dtype=np.uint8), mode="L") if bake_ao else None
        return Image.fromarray(flat, mode="RGB"), ao_img

    ao_vals: np.ndarray | None = None
    if o3d is not None:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(v_high.astype(np.float32)),
            o3d.core.Tensor(f_high.astype(np.uint32)),
        )
        ans = scene.compute_closest_points(o3d.core.Tensor(pos_q))
        hp_ids = np.clip(ans["primitive_ids"].numpy().astype(np.int64), 0, len(f_high) - 1)
        hp_uv = ans["primitive_uvs"].numpy().astype(np.float32)
        u = hp_uv[:, 0:1]
        v = hp_uv[:, 1:2]
        w = 1.0 - u - v
        hf = f_high[hp_ids]
        n_hi = w * n_high_v[hf[:, 0]] + u * n_high_v[hf[:, 1]] + v * n_high_v[hf[:, 2]]
        n_hi /= np.maximum(np.linalg.norm(n_hi, axis=1, keepdims=True), 1e-8)

        if bake_ao:
            diag = float(np.linalg.norm(v_high.max(axis=0) - v_high.min(axis=0)))
            eps = max(diag * 1e-3, 1e-5)
            max_dist = diag * 0.25
            rng = np.random.default_rng(123)
            # Cosine-weighted hemisphere directions in local tangent space
            u1 = rng.random(ao_samples)
            u2 = rng.random(ao_samples)
            r = np.sqrt(u1)
            theta = 2.0 * np.pi * u2
            ldirs = np.stack([r * np.cos(theta), r * np.sin(theta), np.sqrt(np.maximum(0.0, 1.0 - u1))], axis=1).astype(
                np.float32
            )
            hits = np.zeros(len(pos_q), dtype=np.float32)
            origins = pos_q + n_q * eps
            for d in ldirs:
                wdir = d[0] * t_q + d[1] * b_q + d[2] * n_q
                rays = np.concatenate([origins, wdir], axis=1).astype(np.float32)
                rc = scene.cast_rays(o3d.core.Tensor(rays))
                t_hit = rc["t_hit"].numpy()
                hits += ((t_hit > 0.0) & (t_hit < max_dist)).astype(np.float32)
            ao_vals = 1.0 - hits / float(ao_samples)
    else:
        _, idx_v = cKDTree(v_high.astype(np.float64)).query(pos_q.astype(np.float64), k=1)
        n_hi = n_high_v[idx_v]
        if bake_ao:
            ao_vals = np.ones(len(pos_q), dtype=np.float32)

    # Transform high-poly normal into low-poly tangent space (T, B, N)
    ts_x = np.einsum("ij,ij->i", n_hi, t_q)
    ts_y = np.einsum("ij,ij->i", n_hi, b_q)
    ts_z = np.einsum("ij,ij->i", n_hi, n_q)
    # Keep positive Z hemisphere for tangent normals
    ts_z = np.maximum(ts_z, 0.05)
    ts = np.stack([ts_x, ts_y, ts_z], axis=1)
    ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-8)

    norm_img = np.full((res, res, 3), [128, 128, 255], dtype=np.uint8)
    norm_rgb = np.clip((ts * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    norm_img[ys, xs] = norm_rgb
    norm_img = _dilate_uv_islands(norm_img, valid_mask, iterations=8)

    ao_pil: Image.Image | None = None
    if bake_ao and ao_vals is not None:
        ao_arr = np.full((res, res), 255, dtype=np.uint8)
        ao_arr[ys, xs] = np.clip(ao_vals * 255.0 + 0.5, 0, 255).astype(np.uint8)
        ao_arr = _dilate_uv_islands(ao_arr, valid_mask, iterations=8)
        ao_pil = Image.fromarray(ao_arr, mode="L")

    return Image.fromarray(norm_img, mode="RGB"), ao_pil


def _wire_baked_maps_to_material(
    stage,
    mesh_prim,
    work_root: Path,
    layer_dir: Path,
    normal_path: Path | None,
    ao_path: Path | None,
    tag: str,
) -> None:
    """Attach baked tangent-space normal (and optional AO) texture to bound UsdPreviewSurface / OmniPBR materials."""
    if normal_path is None and ao_path is None:
        return
    # Collect unique bound materials from mesh itself and its GeomSubset children
    mat_prims: list[Any] = []
    seen_paths: set[str] = set()
    targets = [mesh_prim] + [c for c in mesh_prim.GetChildren() if c.IsA(UsdGeom.Subset)]
    for tprim in targets:
        mat, _ = UsdShade.MaterialBindingAPI(tprim).ComputeBoundMaterial()
        if mat and mat.GetPrim().IsValid():
            mp = str(mat.GetPath())
            if mp not in seen_paths:
                seen_paths.add(mp)
                mat_prims.append(mat.GetPrim())

    for mat_idx, mat_prim in enumerate(mat_prims):
        sub_tag = f"{tag}_{mat_idx}"
        for child in mat_prim.GetChildren():
            if not child.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(child)
            sid = sh.GetIdAttr().Get()
            impl = sh.GetImplementationSource()
            if sid == "UsdPreviewSurface":
                st_path = mat_prim.GetPath().AppendChild(f"BakedST_{sub_tag}")
                st_sh = UsdShade.Shader.Define(stage, st_path)
                st_sh.CreateIdAttr("UsdPrimvarReader_float2")
                st_sh.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                st_out = st_sh.CreateOutput("result", Sdf.ValueTypeNames.Float2)

                norm_inp = sh.GetInput("normal")
                if normal_path is not None and not (norm_inp and norm_inp.HasConnectedSource()):
                    nt_path = mat_prim.GetPath().AppendChild(f"BakedNormalTex_{sub_tag}")
                    nt = UsdShade.Shader.Define(stage, nt_path)
                    nt.CreateIdAttr("UsdUVTexture")
                    nt.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                        Sdf.AssetPath(_rel_posix(layer_dir, normal_path))
                    )
                    nt.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                    nt.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
                    nt.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
                    nt.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
                    rgb_out = nt.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                    sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(rgb_out)

                ao_inp = sh.GetInput("occlusion")
                if ao_path is not None and not (ao_inp and ao_inp.HasConnectedSource()):
                    ao_sh_path = mat_prim.GetPath().AppendChild(f"BakedAOTex_{sub_tag}")
                    at = UsdShade.Shader.Define(stage, ao_sh_path)
                    at.CreateIdAttr("UsdUVTexture")
                    at.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(_rel_posix(layer_dir, ao_path)))
                    at.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                    at.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
                    r_out = at.CreateOutput("r", Sdf.ValueTypeNames.Float)
                    sh.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(r_out)
                break

            if impl == "sourceAsset":
                mdl_src = str(sh.GetSourceAsset("mdl") or "")
                if "omnipbr" in mdl_src.lower():
                    if normal_path is not None:
                        inp = sh.GetInput("normalmap_texture")
                        if not inp or not inp.Get():
                            sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(
                                Sdf.AssetPath(_rel_posix(layer_dir, normal_path))
                            )
                    break


def _extract_mesh_uv_facevarying(
    mesh_prim, tris: np.ndarray, tri_fv_indices: np.ndarray
) -> tuple[str | None, np.ndarray | None]:
    """Return `(primvar_name, (len(tris), 3, 2) float32 UVs)` if the mesh has a UV primvar, else `(None, None)`."""
    pv_api = UsdGeom.PrimvarsAPI(mesh_prim)
    pv = pv_api.GetPrimvar("st")
    if not pv or not pv.HasValue():
        for cand in pv_api.GetPrimvars():
            if cand.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array):
                pv = cand
                break
    if not pv or not pv.HasValue():
        return None, None
    raw = pv.ComputeFlattened()
    if raw is None or len(raw) == 0:
        return None, None
    uvs = np.asarray(raw, dtype=np.float32)
    interp = pv.GetInterpolation()
    pv_name = pv.GetPrimvarName()
    if interp == UsdGeom.Tokens.vertex:
        return pv_name, uvs[tris]
    if interp == UsdGeom.Tokens.faceVarying:
        if len(uvs) > int(tri_fv_indices.max(initial=0)):
            return pv_name, uvs[tri_fv_indices]
    return None, None


def _run_tier2_on_stage(
    stage,
    work_root: Path,
    layer_dir: Path,
    max_dim_m: float,
    cfg: OptimizeConfig,
) -> tuple[bool, list[MeshOptRecord], int, int, int, int]:
    """Run Tier 2 visual-mesh decimation + optional normal/AO baking on `stage`.

    Collision meshes (`UsdPhysics.CollisionAPI`) NEVER have their geometry modified.
    Returns `(any_decimated, records, orig_vis_tris, opt_vis_tris, orig_col_tris, opt_col_tris)`.
    """
    records: list[MeshOptRecord] = []
    any_decimated = False
    orig_vis_tris = 0
    opt_vis_tris = 0
    orig_col_tris = 0
    opt_col_tris = 0

    mesh_prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    for mesh_idx, prim in enumerate(mesh_prims):
        m = UsdGeom.Mesh(prim)
        pts_raw = m.GetPointsAttr().Get()
        fvc_raw = m.GetFaceVertexCountsAttr().Get()
        fvi_raw = m.GetFaceVertexIndicesAttr().Get()
        if not pts_raw or not fvc_raw or not fvi_raw:
            continue
        pts = np.asarray(pts_raw, dtype=np.float32)
        fvc = np.asarray(fvc_raw, dtype=np.int32)
        fvi = np.asarray(fvi_raw, dtype=np.int32)
        tris, tri_to_orig_face, tri_fv_idx = _triangulate_usd_mesh(pts, fvc, fvi)
        n_tris = len(tris)
        n_verts = len(pts)

        is_col = prim.HasAPI(UsdPhysics.CollisionAPI)
        purpose = m.GetPurposeAttr().Get()
        vis = m.GetVisibilityAttr().Get()
        is_hidden_col = is_col and (purpose == UsdGeom.Tokens.guide or vis == UsdGeom.Tokens.invisible)

        if is_col:
            orig_col_tris += n_tris
            opt_col_tris += n_tris
            # HARD SAFETY GATE: Never modify vertices or faces of CollisionAPI meshes!
            # Only optionally strip non-physical shading attributes on strictly non-rendered collision prims.
            if is_hidden_col and cfg.strip_collision_shading:
                if m.GetNormalsAttr().HasAuthoredValue():
                    prim.RemoveProperty("normals")
                pv_api = UsdGeom.PrimvarsAPI(prim)
                for pv in list(pv_api.GetPrimvars()):
                    pname = pv.GetPrimvarName()
                    if pname.startswith("st") or pname in ("normals", "uv"):
                        prim.RemoveProperty(pv.GetName())
                # Remove visual material subsets on non-rendered collision mesh (PhysX ignores GeomSubsets)
                for child in list(prim.GetChildren()):
                    if child.IsA(UsdGeom.Subset):
                        stage.RemovePrim(child.GetPath())
            records.append(
                MeshOptRecord(
                    prim_path=str(prim.GetPath()),
                    orig_tris=n_tris,
                    opt_tris=n_tris,
                    orig_verts=n_verts,
                    opt_verts=n_verts,
                    status="skipped_collision_preserved",
                )
            )
            continue

        orig_vis_tris += n_tris
        if n_tris < cfg.tier2_min_tris:
            opt_vis_tris += n_tris
            records.append(
                MeshOptRecord(
                    prim_path=str(prim.GetPath()),
                    orig_tris=n_tris,
                    opt_tris=n_tris,
                    orig_verts=n_verts,
                    opt_verts=n_verts,
                    status="skipped_below_min_tris",
                )
            )
            continue

        # Discover material subsets (UsdGeom.Subset)
        subsets = [c for c in prim.GetChildren() if c.IsA(UsdGeom.Subset)]
        n_subsets = len(subsets)
        target_total = auto_target_tris(max_dim_m, num_subsets=n_subsets, override=cfg.target_tris)
        if n_tris <= target_total:
            opt_vis_tris += n_tris
            records.append(
                MeshOptRecord(
                    prim_path=str(prim.GetPath()),
                    orig_tris=n_tris,
                    opt_tris=n_tris,
                    orig_verts=n_verts,
                    opt_verts=n_verts,
                    status="skipped_within_budget",
                    num_subsets=n_subsets,
                )
            )
            continue

        uv_primvar_name, uv_orig_fv = _extract_mesh_uv_facevarying(prim, tris, tri_fv_idx)

        # Build triangle groups per subset (preserving every material assignment!)
        groups: list[tuple[Any, np.ndarray]] = []
        if subsets:
            assigned_mask = np.zeros(n_tris, dtype=bool)
            # Map original polygon face index -> list of triangulated face indices
            orig_face_to_tris: dict[int, list[int]] = {}
            for ti, fi in enumerate(tri_to_orig_face.tolist()):
                orig_face_to_tris.setdefault(fi, []).append(ti)
            for sub_prim in subsets:
                s = UsdGeom.Subset(sub_prim)
                raw_idx = s.GetIndicesAttr().Get() or []
                t_indices: list[int] = []
                for fi in raw_idx:
                    t_indices.extend(orig_face_to_tris.get(int(fi), ()))
                if t_indices:
                    arr = np.asarray(t_indices, dtype=np.int32)
                    assigned_mask[arr] = True
                    groups.append((sub_prim, arr))
            unassigned = np.nonzero(~assigned_mask)[0].astype(np.int32)
            if len(unassigned) > 0:
                groups.append((None, unassigned))
        else:
            groups.append((None, np.arange(n_tris, dtype=np.int32)))

        # Decide upfront whether this mesh will use xatlas re-unwrap or preserve_uv transfer
        will_reunwrap = xatlas is not None and (
            (cfg.tier2_mode == "reunwrap_bake" and (uv_orig_fv is None or len(subsets) == 0))
            or (uv_orig_fv is None and cfg.bake_normal)
        )
        check_uv_seam = bool(
            cfg.protect_uv_seams and uv_orig_fv is not None and not will_reunwrap and _mesh_has_textured_material(prim)
        )

        # Try decimation with surface deviation + UV-seam stretch gates & up to 2 budget-doubling retries
        accepted = False
        fail_reason = "rolled_back_deviation"
        best_result: (
            tuple[
                np.ndarray,
                np.ndarray,
                list[tuple[Any, np.ndarray]],
                float,
                float,
                np.ndarray | None,
                dict[str, float] | None,
            ]
            | None
        ) = None
        cur_budget = target_total

        for attempt in range(3):
            if cur_budget >= n_tris:
                break
            all_v: list[np.ndarray] = []
            all_f: list[np.ndarray] = []
            new_subsets: list[tuple[Any, np.ndarray]] = []
            v_offset = 0
            f_offset = 0

            # Allocate triangle budget across subsets using sqrt(faces) + surface-area weighting
            # so dense decorative subsets (e.g. speaker grills) never starve functional parts (e.g. piano keys).
            group_weights: list[float] = []
            for _sp, t_arr in groups:
                g_t = tris[t_arr]
                v0 = pts[g_t[:, 0]].astype(np.float64)
                v1 = pts[g_t[:, 1]].astype(np.float64)
                v2 = pts[g_t[:, 2]].astype(np.float64)
                area = float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
                group_weights.append(math.sqrt(max(1.0, float(len(t_arr)))) * (1.0 + math.sqrt(max(area, 0.0))))
            tot_weight = max(1e-9, sum(group_weights))
            min_subset_floor = min(1500, max(256, int(cur_budget / max(2, len(groups)))))
            for (_sp_idx, (sub_prim, t_arr)), gw in zip(enumerate(groups), group_weights):
                g_tris = tris[t_arr]
                # Compact vertex subset for this group
                used_v, inv_v = np.unique(g_tris.reshape(-1), return_inverse=True)
                gv = pts[used_v]
                gf = inv_v.reshape(-1, 3).astype(np.int32)
                if len(gf) <= min_subset_floor:
                    dv, df = gv, gf
                else:
                    share = max(min_subset_floor, int(round(cur_budget * (gw / tot_weight))))
                    share = min(len(gf), share)
                    dv, df = _decimate_triangles(gv, gf, share, boundary_weight=10.0)
                all_v.append(dv)
                all_f.append(df + v_offset)
                if sub_prim is not None:
                    new_subsets.append((sub_prim, np.arange(f_offset, f_offset + len(df), dtype=np.int32)))
                v_offset += len(dv)
                f_offset += len(df)

            cand_v = np.concatenate(all_v, axis=0) if all_v else np.zeros((0, 3), dtype=np.float32)
            cand_f = np.concatenate(all_f, axis=0) if all_f else np.zeros((0, 3), dtype=np.int32)
            if len(cand_f) == 0:
                cur_budget *= 2
                continue

            h_ratio, p99_ratio = compute_surface_deviation(pts, tris, cand_v, cand_f)
            geom_ok = h_ratio <= cfg.max_hausdorff_ratio and p99_ratio <= cfg.max_p99_ratio
            cand_uv_fv: np.ndarray | None = None
            uv_stats: dict[str, float] | None = None
            uv_ok = True

            if geom_ok and check_uv_seam and uv_orig_fv is not None:
                cand_uv_fv = _transfer_uvs_nearest_surface(pts, tris, uv_orig_fv, cand_v, cand_f)
                uv_stats = compute_uv_seam_stretch(pts, tris, uv_orig_fv, cand_v, cand_f, cand_uv_fv.reshape(-1, 3, 2))
                uv_ok = (
                    uv_stats["delta_area_frac"] <= cfg.max_uv_seam_area_frac
                    and not (
                        uv_stats["delta_tri_frac"] > cfg.max_uv_seam_tri_frac and uv_stats["delta_area_frac"] > 0.05
                    )
                    and uv_stats["uv_area_ratio"] <= cfg.max_uv_area_ratio
                )

            best_result = (cand_v, cand_f, new_subsets, h_ratio, p99_ratio, cand_uv_fv, uv_stats)
            if geom_ok and uv_ok:
                accepted = True
                break
            fail_reason = "rolled_back_uv_seam" if (geom_ok and not uv_ok) else "rolled_back_deviation"
            cur_budget = min(n_tris - 1, cur_budget * 2)

        if not accepted or best_result is None:
            opt_vis_tris += n_tris
            h_r = best_result[3] if best_result else None
            p99_r = best_result[4] if best_result else None
            uv_st = best_result[6] if best_result else None
            records.append(
                MeshOptRecord(
                    prim_path=str(prim.GetPath()),
                    orig_tris=n_tris,
                    opt_tris=n_tris,
                    orig_verts=n_verts,
                    opt_verts=n_verts,
                    status=fail_reason,
                    hausdorff_ratio=round(h_r, 5) if h_r is not None else None,
                    p99_ratio=round(p99_r, 5) if p99_r is not None else None,
                    uv_seam_area_frac=round(uv_st["area_frac"], 4) if uv_st is not None else None,
                    uv_seam_tri_frac=round(uv_st["tri_frac"], 4) if uv_st is not None else None,
                    uv_area_ratio=round(uv_st["uv_area_ratio"], 3) if uv_st is not None else None,
                    num_subsets=n_subsets,
                )
            )
            continue

        cand_v, cand_f, new_subsets, h_ratio, p99_ratio, precomputed_uv_fv, uv_stats = best_result
        baked_normal_rel: str | None = None
        baked_ao_rel: str | None = None

        use_reunwrap = will_reunwrap

        if use_reunwrap:
            vmapping, indices_uv, uvs_atlas = xatlas.parametrize(cand_v.astype(np.float32), cand_f.astype(np.uint32))
            if len(indices_uv) != len(cand_f) and len(subsets) > 0:
                use_reunwrap = False

        if use_reunwrap:
            cand_v_uv = cand_v[vmapping].astype(np.float32)
            cand_f_uv = indices_uv.astype(np.int32)
            uvs_vertex = uvs_atlas.astype(np.float32)
            final_v = cand_v_uv
            final_f = cand_f_uv
            final_normals = _compute_vertex_normals(final_v, final_f)

            # Write vertex-interpolated UVs preserving original primvar name when present
            out_uv_name = uv_primvar_name or "st"
            pv_api = UsdGeom.PrimvarsAPI(prim)
            for pv in list(pv_api.GetPrimvars()):
                if pv.GetPrimvarName() == out_uv_name:
                    prim.RemoveProperty(pv.GetName())
                    prim.RemoveProperty(pv.GetName() + ":indices")
            st_pv = pv_api.CreatePrimvar(out_uv_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st_pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uvs_vertex]))

            if cfg.bake_normal or cfg.bake_ao:
                tex_dir = layer_dir / "textures"
                tex_dir.mkdir(parents=True, exist_ok=True)
                tag = f"m{mesh_idx}"
                norm_img, ao_img = bake_normal_and_ao_maps(
                    pts,
                    tris,
                    final_v,
                    final_f,
                    uvs_vertex,
                    res=cfg.bake_res,
                    bake_ao=cfg.bake_ao,
                )
                norm_p: Path | None = None
                ao_p: Path | None = None
                bake_png_kw = _png_save_kwargs(cfg.bake_res, cfg.bake_res, cfg.bake_res, cfg.bake_res, cfg.fast_png)
                if cfg.bake_normal:
                    norm_p = tex_dir / f"baked_normal_{tag}.png"
                    norm_img.save(norm_p, **bake_png_kw)
                    baked_normal_rel = str(norm_p.relative_to(work_root))
                if cfg.bake_ao and ao_img is not None:
                    ao_p = tex_dir / f"baked_ao_{tag}.png"
                    ao_img.save(ao_p, **bake_png_kw)
                    baked_ao_rel = str(ao_p.relative_to(work_root))
                _wire_baked_maps_to_material(stage, prim, work_root, layer_dir, norm_p, ao_p, tag)
        else:
            final_v = cand_v
            final_f = cand_f
            final_normals = _compute_vertex_normals(final_v, final_f)
            out_uv_name = uv_primvar_name or "st"
            if uv_orig_fv is not None:
                transferred = (
                    precomputed_uv_fv
                    if precomputed_uv_fv is not None
                    else _transfer_uvs_nearest_surface(pts, tris, uv_orig_fv, final_v, final_f)
                )
                pv_api = UsdGeom.PrimvarsAPI(prim)
                # Remove stale UV primvar (preserving exact original name such as `uv`, `UVMap`, `st`)
                for pv in list(pv_api.GetPrimvars()):
                    if pv.GetPrimvarName() == out_uv_name:
                        prim.RemoveProperty(pv.GetName())
                        prim.RemoveProperty(pv.GetName() + ":indices")
                st_pv = pv_api.CreatePrimvar(
                    out_uv_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
                )
                st_pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in transferred]))
            # Clean any other secondary primvars whose vertex/faceVarying length no longer matches
            pv_api = UsdGeom.PrimvarsAPI(prim)
            for pv in list(pv_api.GetPrimvars()):
                if pv.GetPrimvarName() == out_uv_name:
                    continue
                interp = pv.GetInterpolation()
                if interp in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.vertex):
                    prim.RemoveProperty(pv.GetName())
                    prim.RemoveProperty(pv.GetName() + ":indices")

        # Write decimated geometry back to USD Mesh
        m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in final_v]))
        m.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(final_f)))
        m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(final_f.reshape(-1).tolist()))
        m.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in final_normals]))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        # Recompute extent
        vmin = final_v.min(axis=0)
        vmax = final_v.max(axis=0)
        m.GetExtentAttr().Set(
            Vt.Vec3fArray(
                [
                    Gf.Vec3f(float(vmin[0]), float(vmin[1]), float(vmin[2])),
                    Gf.Vec3f(float(vmax[0]), float(vmax[1]), float(vmax[2])),
                ]
            )
        )
        # Update GeomSubset indices
        for sub_prim, new_idx in new_subsets:
            UsdGeom.Subset(sub_prim).GetIndicesAttr().Set(Vt.IntArray(new_idx.tolist()))

        any_decimated = True
        opt_vis_tris += len(final_f)
        records.append(
            MeshOptRecord(
                prim_path=str(prim.GetPath()),
                orig_tris=n_tris,
                opt_tris=len(final_f),
                orig_verts=n_verts,
                opt_verts=len(final_v),
                status="decimated_reunwrap_bake" if use_reunwrap else "decimated_preserve_uv",
                hausdorff_ratio=round(h_ratio, 5),
                p99_ratio=round(p99_ratio, 5),
                uv_seam_area_frac=round(uv_stats["area_frac"], 4) if uv_stats is not None else None,
                uv_seam_tri_frac=round(uv_stats["tri_frac"], 4) if uv_stats is not None else None,
                uv_area_ratio=round(uv_stats["uv_area_ratio"], 3) if uv_stats is not None else None,
                baked_normal=baked_normal_rel,
                baked_ao=baked_ao_rel,
                num_subsets=n_subsets,
            )
        )

    return any_decimated, records, orig_vis_tris, opt_vis_tris, orig_col_tris, opt_col_tris


# =============================================================================
# End-to-End Single-Asset Optimizer
# =============================================================================


def optimize_asset_dir(
    input_dir: Path,
    output_dir: Path,
    cfg: OptimizeConfig | None = None,
) -> AssetOptReport:
    """Optimize a single OpenFlywheel object asset directory into `output_dir`."""
    _require_pxr()
    t0 = time.monotonic()
    cfg = cfg or OptimizeConfig()
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()

    root_usd = find_root_usd(input_dir)
    is_usdz = root_usd.suffix.lower() == ".usdz"
    orig_bytes = dir_total_bytes(input_dir)

    meta_path = input_dir / "metadata.json"
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}

    with tempfile.TemporaryDirectory(prefix="ofw_opt_") as tmp_str:
        work = Path(tmp_str)
        if is_usdz:
            with zipfile.ZipFile(root_usd, "r") as zf:
                infos = zf.infolist()
                zf.extractall(work)
            # First USD entry in USDZ archive is the root layer
            inner_usd_name = next(
                (i.filename for i in infos if Path(i.filename).suffix.lower() in (".usd", ".usda", ".usdc")),
                None,
            )
            if inner_usd_name is None:
                raise RuntimeError(f"No root USD layer found inside {root_usd}")
            work_root_usd = (work / inner_usd_name).resolve()
        else:
            shutil.copytree(input_dir, work, dirs_exist_ok=True)
            # Ensure copied read-only asset-store files (0444) are writable inside temp working dir
            for wp in work.rglob("*"):
                try:
                    os.chmod(wp, 0o755 if wp.is_dir() else 0o644)
                except OSError:
                    pass
            work_root_usd = (work / root_usd.name).resolve()

        # Open stage for classification, bbox, and material analysis
        stage = Usd.Stage.Open(str(work_root_usd))
        if stage is None:
            raise RuntimeError(f"Failed to open USD stage: {work_root_usd}")
        asset_kind = classify_asset_kind(input_dir, stage=stage, metadata=metadata)
        max_dim_m = get_object_max_dim_m(input_dir, stage=stage, metadata=metadata)
        tex_res_cap = auto_tex_res_cap(max_dim_m, override=cfg.max_tex_res)

        report = AssetOptReport(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            asset_kind=asset_kind,
            max_dim_m=round(max_dim_m, 4),
            tex_res_cap=tex_res_cap,
            orig_bytes=orig_bytes,
            opt_bytes=orig_bytes,
            orig_visual_tris=0,
            opt_visual_tris=0,
            orig_collision_tris=0,
            opt_collision_tris=0,
        )

        # ---- TIER 1: Unbound material pruning, MDL variant pruning, unused file cleanup, texture optimization ----
        if cfg.tier1:
            report.tier1_applied = True
            if cfg.prune_unbound_materials:
                pruned_mats = _prune_unbound_materials_in_stage(stage, stage.GetRootLayer())
                report.pruned_materials.extend(pruned_mats)

            # Release stage before direct Sdf.Layer edits
            del stage

            usd_layers, tex_inputs, mdl_subids = _collect_usd_layer_tree(work_root_usd, work)

            # Prune unused MDL variants & collect live MDL texture references
            mdl_tex_refs: dict[Path, set[str]] = {}
            for mdl_path, active_subs in mdl_subids.items():
                if not mdl_path.is_file():
                    continue
                mdl_txt = mdl_path.read_text(encoding="utf-8", errors="replace")
                if cfg.prune_mdl_variants and active_subs:
                    new_txt, pruned_vars = prune_mdl_unused_variants(mdl_txt, active_subs)
                    if pruned_vars:
                        mdl_path.write_text(new_txt, encoding="utf-8")
                        mdl_txt = new_txt
                        report.pruned_mdl_variants.extend(f"{mdl_path.name}::{v}" for v in pruned_vars)
                for ref in extract_mdl_texture_refs(mdl_txt):
                    resolved = _resolve_rel_asset_path(mdl_path.parent, ref, work)
                    if resolved is not None and resolved.suffix.lower() in IMAGE_EXTS:
                        mdl_tex_refs.setdefault(resolved, set()).add(Path(ref).stem)

            live_textures: dict[Path, set[str]] = {}
            for tp, inps in tex_inputs.items():
                live_textures.setdefault(tp, set()).update(inps)
            for tp, inps in mdl_tex_refs.items():
                live_textures.setdefault(tp, set()).update(inps)

            # Build complete set of live files to keep
            keep_files: set[Path] = {p.resolve() for p in usd_layers}
            keep_files.update(p.resolve() for p in mdl_subids if p.is_file())
            keep_files.update(p.resolve() for p in live_textures if p.is_file())
            if not is_usdz:
                for name in PRESERVED_METADATA_FILES:
                    mp = (work / name).resolve()
                    if mp.is_file():
                        keep_files.add(mp)

            # Prune unreferenced files
            for fpath in sorted(p.resolve() for p in work.rglob("*") if p.is_file()):
                if fpath not in keep_files:
                    rel = str(fpath.relative_to(work.resolve()))
                    fpath.unlink(missing_ok=True)
                    report.pruned_files.append(rel)

            # Optimize every live texture & record path remaps
            abs_remap: dict[Path, Path] = {}
            for tp in sorted(live_textures):
                if not tp.is_file():
                    continue
                role = classify_texture_role(str(tp.relative_to(work.resolve())), live_textures[tp])
                new_p, tstat = optimize_texture_file(
                    tp,
                    role=role,
                    max_res=tex_res_cap,
                    jpeg_quality=cfg.jpeg_quality,
                    fast_png=cfg.fast_png,
                )
                report.textures_optimized.append(tstat)
                if new_p.resolve() != tp.resolve():
                    abs_remap[tp.resolve()] = new_p.resolve()

            # Rewrite USD layers & MDL files if any texture changed path/extension
            if abs_remap:
                for lpath in usd_layers:
                    _rewrite_usd_layer_asset_paths(lpath, abs_remap, work)
                for mdl_path in mdl_subids:
                    if not mdl_path.is_file():
                        continue
                    mdl_txt = mdl_path.read_text(encoding="utf-8", errors="replace")
                    rel_remap: dict[str, str] = {}
                    for ref in extract_mdl_texture_refs(mdl_txt):
                        orig_abs = (mdl_path.parent / ref).resolve()
                        if orig_abs in abs_remap:
                            new_rel = os.path.relpath(abs_remap[orig_abs], mdl_path.parent.resolve()).replace("\\", "/")
                            rel_remap[ref] = new_rel
                    if rel_remap:
                        new_txt, n_rw = rewrite_mdl_texture_refs(mdl_txt, rel_remap)
                        if n_rw > 0:
                            mdl_path.write_text(new_txt, encoding="utf-8")

            stage = Usd.Stage.Open(str(work_root_usd))

        # ---- TIER 2: High-poly visual mesh decimation & baking with hard safety gates ----
        # Estimate geometry payload size (USD layers only, excluding textures)
        usd_payload_bytes = sum(
            p.stat().st_size for p in work.rglob("*") if p.is_file() and p.suffix.lower() in (".usd", ".usda", ".usdc")
        )
        usd_payload_mb = usd_payload_bytes / 1_000_000.0

        skip_reason: str | None = None
        if not cfg.tier2:
            skip_reason = "tier2_disabled"
        elif asset_kind in TIER2_FORBIDDEN_KINDS:
            skip_reason = f"safety_gate_kind_{asset_kind}"
        elif stage_has_deformable_schema(stage):
            skip_reason = "safety_gate_deformable_schema"
        elif not cfg.force_tier2 and usd_payload_mb < cfg.tier2_min_mb:
            skip_reason = f"usd_geometry_below_{cfg.tier2_min_mb:.1f}MB ({usd_payload_mb:.2f}MB)"

        if skip_reason is not None:
            report.tier2_skip_reason = skip_reason
            # Still record triangle counts for telemetry
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Mesh):
                    m = UsdGeom.Mesh(prim)
                    fvc = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], dtype=np.int32)
                    tris_n = int(np.maximum(0, fvc - 2).sum())
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        report.orig_collision_tris += tris_n
                        report.opt_collision_tris += tris_n
                    else:
                        report.orig_visual_tris += tris_n
                        report.opt_visual_tris += tris_n
        else:
            any_dec, m_recs, ov, optv, oc, optc = _run_tier2_on_stage(stage, work, work_root_usd.parent, max_dim_m, cfg)
            report.tier2_applied = any_dec
            report.meshes = m_recs
            report.orig_visual_tris = ov
            report.opt_visual_tris = optv
            report.orig_collision_tris = oc
            report.opt_collision_tris = optc
            if any_dec or cfg.strip_collision_shading:
                stage.GetRootLayer().Save()

        del stage

        # Compact edited USD layers via fresh binary Crate export (reclaims dead append-only Save() blocks)
        stage_modified = bool(report.pruned_materials or report.tier2_applied or cfg.strip_collision_shading)
        if cfg.convert_usda_to_usdc or stage_modified:
            layer_remap: dict[Path, Path] = {}
            for p in sorted(work.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".usd", ".usda", ".usdc"):
                    old_p = p.resolve()
                    # Only rename root .usda when inside a USDZ archive (unpacked assets keep their root filename)
                    if not is_usdz and old_p == work_root_usd.resolve() and old_p.suffix.lower() == ".usda":
                        continue
                    force_compact = stage_modified and (old_p == work_root_usd.resolve())
                    new_p = _compact_or_convert_layer_to_usdc(old_p, force_reexport=force_compact).resolve()
                    if new_p != old_p:
                        layer_remap[old_p] = new_p
                        if old_p == work_root_usd.resolve():
                            work_root_usd = new_p
            if layer_remap:
                for p in sorted(work.rglob("*")):
                    if p.is_file() and p.suffix.lower() in (".usd", ".usda", ".usdc"):
                        _rewrite_usd_layer_asset_paths(p.resolve(), layer_remap, work)

        # ---- Write final output directory atomically ----
        output_dir.mkdir(parents=True, exist_ok=True)
        # Copy sidecar JSONs (metadata.json, description.json, spec.json) with writable permissions
        for name in PRESERVED_METADATA_FILES:
            src_meta = input_dir / name
            if src_meta.is_file():
                _copy_writable(src_meta, output_dir / name)

        if is_usdz:
            # Pack root USD first, then all remaining files inside work dir
            entries: list[tuple[Path, str]] = []
            root_rel = str(work_root_usd.relative_to(work.resolve())).replace("\\", "/")
            entries.append((work_root_usd, root_rel))
            for fpath in sorted(p.resolve() for p in work.rglob("*") if p.is_file()):
                if fpath == work_root_usd.resolve():
                    continue
                rel = str(fpath.relative_to(work.resolve())).replace("\\", "/")
                entries.append((fpath, rel))
            out_usd = output_dir / root_usd.name
            pack_usdz(out_usd, entries)
        else:
            # Clean stale texture files in output_dir if overwriting
            out_tex = output_dir / "textures"
            if out_tex.exists():
                shutil.rmtree(out_tex)
            for fpath in sorted(p.resolve() for p in work.rglob("*") if p.is_file()):
                rel = fpath.relative_to(work.resolve())
                if len(rel.parts) == 1 and rel.name in PRESERVED_METADATA_FILES:
                    continue
                _copy_writable(fpath, output_dir / rel)
            out_usd = output_dir / root_usd.name

        # Assert zero unresolved local dependencies
        unresolved = verify_zero_unresolved_dependencies(out_usd)
        report.unresolved_local_deps = unresolved
        if unresolved:
            raise RuntimeError(f"Unresolved local dependencies in {out_usd}: {unresolved}")

        report.opt_bytes = dir_total_bytes(output_dir)
        report.elapsed_s = round(time.monotonic() - t0, 3)
        return report


# =============================================================================
# Full-Library Storage Savings Projection (--project-savings)
# =============================================================================


def project_library_savings(
    manifest_path: Path,
    *,
    heavy_threshold_mb: float = 20.0,
    ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute Tier 1 + Tier 2 storage savings projection across a Release manifest (.json or .json.gz)."""
    r = {**PROJECTION_DEFAULTS, **(ratios or {})}
    manifest_path = Path(manifest_path)
    opener = gzip.open if manifest_path.suffix == ".gz" else open
    with opener(manifest_path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    files = data.get("files", data)

    objects: dict[str, dict[str, Any]] = {}
    for rel_path, meta in files.items():
        parts = rel_path.split("/")
        if len(parts) < 6 or parts[0] != "Assets" or parts[1] != "Object":
            continue
        oid = "/".join(parts[2:6])
        sz = int(meta[1]) if isinstance(meta, (list, tuple)) else int(meta.get("size", 0))
        entry = objects.setdefault(
            oid,
            {
                "library": parts[2],
                "kind": parts[3],
                "category": parts[4],
                "total_bytes": 0,
                "usdz_bytes": 0,
                "usd_bytes": 0,
                "tex_bytes": 0,
                "other_bytes": 0,
                "file_count": 0,
            },
        )
        entry["total_bytes"] += sz
        entry["file_count"] += 1
        ext = Path(rel_path).suffix.lower()
        if ext == ".usdz":
            entry["usdz_bytes"] += sz
        elif ext in (".usd", ".usda", ".usdc"):
            entry["usd_bytes"] += sz
        elif ext in IMAGE_EXTS:
            entry["tex_bytes"] += sz
        else:
            entry["other_bytes"] += sz

    def _estimate_one(obj: dict[str, Any]) -> tuple[int, int]:
        """Return `(tier1_saved_bytes, tier2_saved_bytes)` respecting Tier 2 safety gates."""
        kind = obj["kind"]
        t1_saved = 0
        t2_saved = 0

        # Unpacked texture savings (Tier 1)
        if obj["tex_bytes"] > 0:
            t1_saved += int(round(obj["tex_bytes"] * (1.0 - r["unpacked_tex_keep_ratio"])))

        # USDZ archive savings: split between Tier 1 (embedded textures/unused bundles) and Tier 2 (pure mesh)
        usdz_b = obj["usdz_bytes"]
        if usdz_b > 0:
            if usdz_b >= 20_000_000:
                if kind in TIER2_FORBIDDEN_KINDS:
                    # Only Tier 1 texture compression (no geometry decimation!)
                    t1_saved += int(round(usdz_b * (1.0 - r["usdz_heavy_tex_keep_ratio"])))
                else:
                    # Heavy rigid/clutter USDZ: ~65% of savings from Tier 1 textures/bloat, ~35% from Tier 2 mesh
                    total_keep = r["usdz_heavy_tex_keep_ratio"]
                    tot_save = int(round(usdz_b * (1.0 - total_keep)))
                    t1_saved += int(round(tot_save * 0.65))
                    t2_saved += tot_save - int(round(tot_save * 0.65))
            elif usdz_b >= 5_000_000:
                tot_save = int(round(usdz_b * (1.0 - r["usdz_medium_keep_ratio"])))
                if kind in TIER2_FORBIDDEN_KINDS:
                    t1_saved += int(round(tot_save * 0.80))
                else:
                    t1_saved += int(round(tot_save * 0.70))
                    t2_saved += tot_save - int(round(tot_save * 0.70))
            else:
                t1_saved += int(round(usdz_b * (1.0 - r["usdz_small_keep_ratio"])))

        # Unpacked .usd/.usdc high-poly mesh savings (Tier 2 ONLY, strictly gated by kind & >=5 MB)
        if obj["usd_bytes"] >= 5_000_000 and kind not in TIER2_FORBIDDEN_KINDS:
            t2_saved += int(round(obj["usd_bytes"] * (1.0 - r["tier2_heavy_geom_keep_ratio"])))

        # Clamp total savings to <= 95% of object size
        max_save = int(round(obj["total_bytes"] * 0.95))
        if t1_saved + t2_saved > max_save:
            scale = max_save / float(max(1, t1_saved + t2_saved))
            t1_saved = int(round(t1_saved * scale))
            t2_saved = max_save - t1_saved
        return t1_saved, t2_saved

    threshold_bytes = int(round(heavy_threshold_mb * 1_000_000))
    all_stats = {"count": 0, "orig_bytes": 0, "tier1_saved_bytes": 0, "tier2_saved_bytes": 0}
    heavy_stats = {"count": 0, "orig_bytes": 0, "tier1_saved_bytes": 0, "tier2_saved_bytes": 0}
    by_kind: dict[str, dict[str, int]] = {}
    by_cat: dict[str, dict[str, int]] = {}

    for oid, obj in objects.items():
        t1, t2 = _estimate_one(obj)
        tot = obj["total_bytes"]
        all_stats["count"] += 1
        all_stats["orig_bytes"] += tot
        all_stats["tier1_saved_bytes"] += t1
        all_stats["tier2_saved_bytes"] += t2

        if tot >= threshold_bytes:
            heavy_stats["count"] += 1
            heavy_stats["orig_bytes"] += tot
            heavy_stats["tier1_saved_bytes"] += t1
            heavy_stats["tier2_saved_bytes"] += t2

        kd = by_kind.setdefault(
            obj["kind"], {"count": 0, "orig_bytes": 0, "tier1_saved_bytes": 0, "tier2_saved_bytes": 0}
        )
        kd["count"] += 1
        kd["orig_bytes"] += tot
        kd["tier1_saved_bytes"] += t1
        kd["tier2_saved_bytes"] += t2

        cat_key = f"{obj['kind']}/{obj['category']}"
        cd = by_cat.setdefault(cat_key, {"count": 0, "orig_bytes": 0, "tier1_saved_bytes": 0, "tier2_saved_bytes": 0})
        cd["count"] += 1
        cd["orig_bytes"] += tot
        cd["tier1_saved_bytes"] += t1
        cd["tier2_saved_bytes"] += t2

    def _fmt_bucket(b: dict[str, int]) -> dict[str, Any]:
        orig = b["orig_bytes"]
        t1 = b["tier1_saved_bytes"]
        t2 = b["tier2_saved_bytes"]
        saved = t1 + t2
        after = orig - saved
        return {
            "count": b["count"],
            "orig_gb": round(orig / 1e9, 3),
            "tier1_saved_gb": round(t1 / 1e9, 3),
            "tier2_saved_gb": round(t2 / 1e9, 3),
            "total_saved_gb": round(saved / 1e9, 3),
            "projected_gb": round(after / 1e9, 3),
            "saved_pct": round((saved / orig) * 100.0, 2) if orig > 0 else 0.0,
        }

    top_categories = [
        {"category": k, **_fmt_bucket(v)}
        for k, v in sorted(by_cat.items(), key=lambda kv: -(kv[1]["tier1_saved_bytes"] + kv[1]["tier2_saved_bytes"]))[
            :20
        ]
    ]

    return {
        "release": data.get("release"),
        "manifest": str(manifest_path),
        "heavy_threshold_mb": heavy_threshold_mb,
        "all_objects": _fmt_bucket(all_stats),
        "heavy_objects": _fmt_bucket(heavy_stats),
        "by_kind": {k: _fmt_bucket(v) for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1]["orig_bytes"])},
        "top_20_savings_categories": top_categories,
    }


def _resolve_batch_rel(inp: Path, in_root: Path | None) -> Path:
    """Resolve output relative path for batch mode, preserving `Assets/Object/...` layout when present."""
    if in_root is not None:
        try:
            return inp.resolve().relative_to(in_root.resolve())
        except ValueError:
            pass
    parts = inp.resolve().parts
    if "Assets" in parts:
        idx = parts.index("Assets")
        return Path(*parts[idx:])
    return Path(*parts[-4:]) if len(parts) >= 4 else Path(inp.name)


def _optimize_one_worker(task: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    inp_s, out_s, cfg_dict = task
    inp = Path(inp_s)
    out = Path(out_s)
    cfg = OptimizeConfig(**cfg_dict)
    t0 = time.monotonic()
    orig_b = dir_total_bytes(inp) if inp.is_dir() else 0
    try:
        rep = optimize_asset_dir(inp, out, cfg)
        item = rep.to_dict()
        item["status"] = "ok"
        return item
    except Exception as exc:
        return {
            "status": "error",
            "input_dir": str(inp),
            "output_dir": str(out),
            "orig_bytes": orig_b,
            "opt_bytes": orig_b,
            "orig_mb": round(orig_b / 1_000_000, 3),
            "opt_mb": round(orig_b / 1_000_000, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.monotonic() - t0, 3),
        }


def optimize_batch(
    inputs: list[Path],
    out_root: Path,
    cfg: OptimizeConfig | None = None,
    *,
    workers: int = 1,
    in_root: Path | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Optimize a batch of object asset directories with fault-tolerance and aggregate telemetry."""
    t0 = time.monotonic()
    cfg = cfg or OptimizeConfig()
    out_root = Path(out_root).resolve()
    cfg_dict = asdict(cfg)

    tasks: list[tuple[str, str, dict[str, Any]]] = []
    for raw_inp in inputs:
        inp = Path(raw_inp).resolve()
        rel = _resolve_batch_rel(inp, in_root)
        out = out_root / rel
        tasks.append((str(inp), str(out), cfg_dict))

    items: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1 and not fail_fast:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_optimize_one_worker, t): idx for idx, t in enumerate(tasks)}
            ordered: list[dict[str, Any] | None] = [None] * len(tasks)
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                try:
                    ordered[idx] = fut.result()
                except Exception as exc:
                    inp_s, out_s, _ = tasks[idx]
                    ordered[idx] = {
                        "status": "error",
                        "input_dir": inp_s,
                        "output_dir": out_s,
                        "orig_bytes": 0,
                        "opt_bytes": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            items = [x for x in ordered if x is not None]
    else:
        for t in tasks:
            res = _optimize_one_worker(t)
            items.append(res)
            if fail_fast and res.get("status") != "ok":
                break

    ok_items = [x for x in items if x.get("status") == "ok"]
    err_items = [x for x in items if x.get("status") != "ok"]
    orig_total = sum(int(x.get("orig_bytes", 0)) for x in ok_items)
    opt_total = sum(int(x.get("opt_bytes", 0)) for x in ok_items)
    saved_total = orig_total - opt_total

    by_kind: dict[str, dict[str, Any]] = {}
    for x in ok_items:
        k = str(x.get("asset_kind", "Unknown"))
        bk = by_kind.setdefault(k, {"count": 0, "tier2_applied": 0, "orig_bytes": 0, "opt_bytes": 0})
        bk["count"] += 1
        bk["tier2_applied"] += 1 if x.get("tier2_applied") else 0
        bk["orig_bytes"] += int(x.get("orig_bytes", 0))
        bk["opt_bytes"] += int(x.get("opt_bytes", 0))
    for bk in by_kind.values():
        ob, nb = bk["orig_bytes"], bk["opt_bytes"]
        bk["orig_gb"] = round(ob / 1e9, 4)
        bk["opt_gb"] = round(nb / 1e9, 4)
        bk["saved_pct"] = round((1.0 - nb / ob) * 100.0, 2) if ob > 0 else 0.0
        bk["compression_ratio"] = round(ob / nb, 3) if nb > 0 else 0.0

    summary = {
        "total": len(items),
        "succeeded": len(ok_items),
        "failed": len(err_items),
        "tier2_applied": sum(1 for x in ok_items if x.get("tier2_applied")),
        "tier2_skipped": sum(1 for x in ok_items if not x.get("tier2_applied")),
        "unresolved_dep_failures": sum(1 for x in ok_items if x.get("unresolved_local_deps")),
        "orig_bytes": orig_total,
        "opt_bytes": opt_total,
        "orig_gb": round(orig_total / 1e9, 4),
        "opt_gb": round(opt_total / 1e9, 4),
        "saved_gb": round(saved_total / 1e9, 4),
        "saved_pct": round((saved_total / orig_total) * 100.0, 2) if orig_total > 0 else 0.0,
        "compression_ratio": round(orig_total / opt_total, 3) if opt_total > 0 else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "by_kind": by_kind,
    }
    return {"summary": summary, "items": items, "errors": err_items}


# =============================================================================
# CLI Entry Point
# =============================================================================


def _add_opt_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-tier1", action="store_true", help="Disable Tier 1 texture/package optimization")
    p.add_argument("--no-tier2", action="store_true", help="Disable Tier 2 high-poly visual mesh decimation")
    p.add_argument("--max-tex-res", type=int, default=None, help="Override max texture resolution (px)")
    p.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY, help="JPEG quality for opaque albedos")
    p.add_argument(
        "--fast-png",
        action="store_true",
        help="Use faster PNG compression (compress_level=4, no optimize=True) for >2048px PNGs (~7x speedup)",
    )
    p.add_argument("--no-prune-unbound", action="store_true", help="Do not prune unbound orphan materials")
    p.add_argument("--no-prune-mdl", action="store_true", help="Do not prune unused MDL variant blocks")
    p.add_argument("--keep-collision-shading", action="store_true", help="Keep normals/UVs on hidden collision meshes")
    p.add_argument("--tier2-min-mb", type=float, default=DEFAULT_TIER2_MIN_MB, help="Min USD geometry MB for Tier 2")
    p.add_argument("--tier2-min-tris", type=int, default=DEFAULT_TIER2_MIN_TRIS, help="Min visual tris for Tier 2")
    p.add_argument("--target-tris", type=int, default=None, help="Override target visual triangle count")
    p.add_argument(
        "--tier2-mode",
        choices=("preserve_uv", "reunwrap_bake"),
        default="preserve_uv",
        help="Tier 2 UV/baking mode",
    )
    p.add_argument("--no-bake-normal", action="store_true", help="Disable tangent-space normal baking in reunwrap_bake")
    p.add_argument("--bake-ao", action="store_true", help="Also bake ambient occlusion map in reunwrap_bake")
    p.add_argument("--bake-res", type=int, default=1024, help="Resolution for baked normal/AO textures")
    p.add_argument(
        "--no-protect-uv-seams",
        action="store_true",
        help="Disable UV-seam cross-island stretch detection & Tier-1 rollback in Tier 2 preserve_uv mode",
    )
    p.add_argument("--force-tier2", action="store_true", help="Run Tier 2 even if USD geometry < tier2-min-mb")


def _cfg_from_args(args: argparse.Namespace) -> OptimizeConfig:
    return OptimizeConfig(
        tier1=not args.no_tier1,
        tier2=not args.no_tier2,
        max_tex_res=args.max_tex_res,
        jpeg_quality=args.jpeg_quality,
        fast_png=args.fast_png,
        prune_unbound_materials=not args.no_prune_unbound,
        prune_mdl_variants=not args.no_prune_mdl,
        strip_collision_shading=not args.keep_collision_shading,
        tier2_min_mb=args.tier2_min_mb,
        tier2_min_tris=args.tier2_min_tris,
        target_tris=args.target_tris,
        tier2_mode=args.tier2_mode,
        bake_normal=not args.no_bake_normal,
        bake_ao=args.bake_ao,
        bake_res=args.bake_res,
        protect_uv_seams=not args.no_protect_uv_seams,
        force_tier2=args.force_tier2,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenFlywheel two-tier USD/USDZ object asset optimizer & high-to-low normal/AO baker."
    )
    parser.add_argument(
        "--project-savings",
        type=Path,
        default=None,
        help="Analyze a Release manifest (.json.gz) and print full-library Tier 1 + Tier 2 savings projection.",
    )
    parser.add_argument("--heavy-mb", type=float, default=20.0, help="Threshold in MB for heavy object cohort.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")

    sub = parser.add_subparsers(dest="cmd")

    p_opt = sub.add_parser("optimize", help="Optimize a single object asset directory.")
    p_opt.add_argument("input_dir", type=Path, help="Input object asset directory")
    p_opt.add_argument("--out", type=Path, required=True, help="Output object asset directory")
    _add_opt_flags(p_opt)

    p_batch = sub.add_parser("batch", help="Optimize multiple object asset directories with fault-tolerant summary.")
    p_batch.add_argument("inputs", type=Path, nargs="*", help="Object directories to optimize")
    p_batch.add_argument("--inputs-file", type=Path, default=None, help="Text file listing one input dir per line")
    p_batch.add_argument("--in-root", type=Path, default=None, help="Optional base root to compute relative out paths")
    p_batch.add_argument("--out-root", type=Path, required=True, help="Output root directory")
    p_batch.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes")
    p_batch.add_argument("--fail-fast", action="store_true", help="Abort batch on first asset error")
    _add_opt_flags(p_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.project_savings is not None:
        proj = project_library_savings(args.project_savings, heavy_threshold_mb=args.heavy_mb)
        text = json.dumps(proj, indent=2, ensure_ascii=False)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    if args.cmd == "optimize":
        cfg = _cfg_from_args(args)
        rep = optimize_asset_dir(args.input_dir, args.out, cfg)
        text = json.dumps(rep.to_dict(), indent=2, ensure_ascii=False)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    if args.cmd == "batch":
        cfg = _cfg_from_args(args)
        inp_list: list[Path] = list(args.inputs or [])
        if args.inputs_file is not None:
            for line in args.inputs_file.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    p = Path(s)
                    if not p.is_absolute() and args.in_root is not None:
                        p = args.in_root / p
                    inp_list.append(p)
        result = optimize_batch(
            inp_list,
            args.out_root,
            cfg,
            workers=max(1, int(args.workers)),
            in_root=args.in_root,
            fail_fast=bool(args.fail_fast),
        )
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 1 if (args.fail_fast and result["summary"]["failed"] > 0) else 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
