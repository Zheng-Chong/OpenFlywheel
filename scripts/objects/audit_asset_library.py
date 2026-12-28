#!/usr/bin/env python3
"""Unified pre-submission & library quality gate for OpenFlywheel 3D object and scene assets.

Zero mandatory extra dependencies beyond CPU Python stdlib + Pillow + NumPy; automatically
enhances USD/USDC/USDZ inspection with OpenUSD (`pxr` / `UsdUtils.ComputeAllDependencies`)
when available in the environment.

Six quality gate rule groups (each finding classified as `ERROR` or `WARNING`):
  1. Dangling texture & layer references (`ERROR`):
     - ASCII `.usd`/`.usda` `@...@` references
     - `.mdl` `texture_2d("...")` references (on disk and inside `.usdz`)
     - `metadata.json` declared textures (`texture_refs`, `textures`, `missing_textures`, `has_textures`)
     - Binary `.usdc` & `.usdz` `Sdf.AssetPath` / `UsdUVTexture` / layer dependencies via `pxr`
       (with pure-CPU `.usdz` zip + `.usda`/`.mdl` fallback when `pxr` is unavailable)
  2. Hardcoded absolute paths (`ERROR`):
     - Blocks host/machine-specific paths (`/data/robodojo-assets`, `/mnt/`, `/home/`, `/Users/`,
       Windows drive paths `C:\\`, or any POSIX absolute path) inside USD/MDL references.
  3. All-black source textures & missing `OmniPBR.mdl` (`ERROR` / `WARNING`):
     - Detects corrupted all-zero `[0, 0, 0]` albedo/color PNG/JPG textures on disk or inside `.usdz`
       (`ERROR`, skipping physically valid zero-valued auxiliary PBR maps like metallic/emissive).
     - Detects pure `UsdPreviewSurface` USD assets lacking `OmniPBR.mdl` / MDL surface binding
       (`WARNING`, recommending `scripts/objects/fix_objaverse_materials.py` to prevent Isaac Sim 5.1
       async JIT black-render races).
  4. Preview render vs caption semantic/color consistency (`ERROR` / `WARNING`):
     - Flags `Rigid/*` objects mislabeled with articulated terms (`articulated`, `可动`, `关节`) (`ERROR`).
     - Reuses `partnet_mobility.classify_rgb` (HSV gating) on `preview/sim.png`: catches all-black or
       blank renders (`ERROR`), dark-black foreground vs vibrant/bright caption (`ERROR`), and
       achromatic renders (`s95 < 0.08`) whose `description.json` claims chromatic colors (`WARNING`).
     - Flags `thumbnail.png` without `preview/sim.png` (`WARNING: upstream_thumb_only`).
  5. Metadata integrity (`ERROR` / `WARNING`):
     - Verifies `metadata.json` and `description.json` existence & valid JSON.
     - Validates `physics.size` (3 finite non-negative numbers with >= 2 positive axes, supporting
       planar deformable cloths).
     - Checks `runtime_ready` type & consistency against missing textures, invalid size, all-black
       albedo textures, and `check.json` / `basic_acceptance.json`.
     - Validates bilingual `description.json["names"]` using `object_names.problems()`.
  6. Size budget & unreferenced waste gate (`WARNING`):
     - Flags single objects exceeding `--max-mb` (default 20 MB), textures exceeding `--max-tex-res`
       (default 2048 px), and unreferenced redundant textures inside `.usdz` packages, with
       actionable `scripts/objects/optimize_assets.py` optimization hints.

Usage:
    python3 scripts/objects/audit_asset_library.py /path/to/Assets --check-scenes --json
    python3 scripts/objects/audit_asset_library.py /path/to/submit_staging --check-scenes --strict
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import posixpath
import re
import sys
from typing import Any
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import object_names  # noqa: E402
import partnet_mobility  # noqa: E402

SCHEMA_VERSION = 1

USD_EXTS = frozenset({".usd", ".usda", ".usdc", ".usdz"})
TEXT_USD_EXTS = frozenset({".usd", ".usda"})
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tga", ".tif", ".tiff", ".webp"})
TEXTURE_REF_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".tif", ".tiff", ".webp", ".exr", ".hdr", ".ktx2", ".dds"}
)
ASSET_REF_EXTS = USD_EXTS | TEXTURE_REF_EXTS | frozenset({".mdl", ".mtlx", ".vdb", ".abc"})

# Isaac Sim / Omniverse built-in MDL modules resolved by Kit search paths rather than local files.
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
        "omnipbrbase.mdl",
        "omniimage.mdl",
    }
)

# Auxiliary non-albedo PBR maps where an all-zero [0, 0, 0] image is physically valid (e.g. dielectric metallic=0).
AUX_ZERO_VALID_MAP_RE = re.compile(
    r"(?:^|[_\-.])("
    r"metallic|metalness|metal|met|emissive|emission|emit|roughness|rough|rgh|gloss|glossiness|"
    r"opacity|alpha|mask|height|disp|displacement|bump|normal|nrm|norm|nor|ao|occlusion|"
    r"ambient[_\-]?occlusion|specular|spec|clearcoat|coat|sheen|transmission|translucency|"
    r"subsurface|sss|orm|arm|rma|mrao"
    r")(?:$|[_\-.0-9])",
    re.IGNORECASE,
)

# Regex patterns for ASCII USD, MDL, binary USDC fallback, and semantic checks.
_USDA_ASSET_RE = re.compile(r"@([^@\r\n]+)@")
_MDL_TEX2D_RE = re.compile(r'texture_2d\s*\(\s*"([^"]*)"')
_USD_PREVIEW_SURFACE_RE = re.compile(r'info:id\s*=\s*"UsdPreviewSurface"')
_USD_UV_TEXTURE_RE = re.compile(r'info:id\s*=\s*"UsdUVTexture"')
_USD_MDL_SURFACE_RE = re.compile(
    r"(?:outputs:mdl:surface|info:mdl:sourceAsset|OmniPBR\.mdl|OmniSurface(?:Lite)?\.mdl|OmniGlass\.mdl)",
    re.IGNORECASE,
)
_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]|^\\\\[^\\]")
_BINARY_FORBIDDEN_ABS_RE = re.compile(
    rb"(?:"
    rb"/data/robodojo-assets[^\x00-\x1f\"'@<>\\]{0,240}"
    rb"|/mnt/[^\x00-\x1f\"'@<>\\]{1,240}"
    rb"|/home/[^\x00-\x1f\"'@<>\\]{1,240}"
    rb"|/Users/[^\x00-\x1f\"'@<>\\]{1,240}"
    rb"|[A-Za-z]:\\[^\x00-\x1f\"'@<>]{1,240}"
    rb")"
)
_FORBIDDEN_ABS_PREFIXES = (
    "/data/robodojo-assets",
    "/data/",
    "/mnt/",
    "/home/",
    "/Users/",
    "/opt/",
    "/var/",
    "/tmp/",
    "/scratch/",
    "/root/",
)

# Rule 4 semantic & color patterns.
_RIGID_ARTICULATED_EN_RE = re.compile(
    r"(?<!\bno )(?<!\bnon-)(?<!\bnon )(?<!\bnot )(?<!\bwithout )\barticulated\b",
    re.IGNORECASE,
)
_RIGID_ARTICULATED_ZH_RE = re.compile(r"(?<!不)可动|(?<!无)关节")

_CHROMATIC_EN_RE = re.compile(
    r"\b("
    r"red|crimson|scarlet|maroon|burgundy|"
    r"blue|navy|cyan|teal|turquoise|indigo|azure|"
    r"green|emerald|lime|olive|mint|sage|"
    r"yellow|gold|golden|amber|mustard|"
    r"orange|coral|peach|"
    r"purple|violet|lavender|magenta|plum|"
    r"pink|rose|"
    r"brown|tan|chestnut|mahogany|wooden|wood-colored|copper|bronze|khaki|ochre"
    r")\b",
    re.IGNORECASE,
)
_CHROMATIC_ZH_RE = re.compile(
    r"(?:红|蓝|绿|黄|橙|紫|棕|褐|橘|咖啡色|青色|木色|金黄|古铜|粉色|粉红|桃红|酒红|浅棕|深棕)"
)
_BRIGHT_OR_COLOR_EN_RE = re.compile(r"\b(white|beige|cream|ivory|silver|light\s+gr[ae]y)\b", re.IGNORECASE)
_BRIGHT_OR_COLOR_ZH_RE = re.compile(r"(?:白色|米色|奶油色|象牙白|浅灰)")
_BLACK_DESC_EN_RE = re.compile(r"\b(black|charcoal|jet[- ]black|ebony|obsidian|dark\s+gr[ae]y)\b", re.IGNORECASE)
_BLACK_DESC_ZH_RE = re.compile(r"(?:黑色|纯黑|炭黑|墨黑|深黑|深灰)")

_ACHROMATIC_CLASSES = frozenset({"black", "grey", "light grey", "white"})

ALL_BLACK_MAX_RGB = 2
PREVIEW_BLACK_MAX_RGB = 5
PREVIEW_BLACK_P95_RGB = 15.0
PREVIEW_BLACK_MEAN_RGB = 10.0
PREVIEW_BLANK_STD_RGB = 1.5
PREVIEW_ACHROMATIC_S95 = 0.08
PREVIEW_DARK_FG_V50 = 0.14
PREVIEW_DARK_FG_V95 = 0.25

OBJECT_KINDS = frozenset({"Rigid", "Articulation", "Clutter", "Deformable", "Dynamic", "Garment", "Fluid"})
PREVIEW_REL_FILENAMES = frozenset({"sim.png", "thumbnail.png", "preview.png", "render.png"})


@dataclass
class Issue:
    """Single audit finding."""

    rule: str
    code: str
    severity: str  # "ERROR" or "WARNING"
    message: str
    path: str | None = None
    hint: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rule": self.rule,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.path is not None:
            out["path"] = self.path
        if self.hint is not None:
            out["hint"] = self.hint
        if self.details:
            out["details"] = self.details
        return out


@dataclass
class AssetAuditResult:
    """Audit outcome for one object or scene directory."""

    asset_id: str
    asset_type: str  # "object" or "scene"
    path: str
    namespace: str | None = None
    size_bytes: int = 0
    pxr_used: bool = False
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "WARNING")

    @property
    def ok(self) -> bool:
        return self.error_count == 0

    @property
    def strict_ok(self) -> bool:
        return self.error_count == 0 and self.warning_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "asset_type": self.asset_type,
            "namespace": self.namespace,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / 1_000_000, 3),
            "pxr_used": self.pxr_used,
            "ok": self.ok,
            "strict_ok": self.strict_ok,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [item.to_dict() for item in self.issues],
            "stats": self.stats,
        }


@dataclass(frozen=True)
class AuditTarget:
    """Discovered object or scene directory to audit."""

    asset_id: str
    asset_type: str  # "object" or "scene"
    path: Path
    namespace: str | None = None
    assets_root: Path | None = None


@dataclass
class AuditConfig:
    """Configuration options for the asset library quality gate."""

    max_mb: float = 20.0
    max_tex_res: int = 2048
    check_scenes: bool = False
    strict: bool = False
    use_pxr: bool | None = None
    preview_roots: tuple[Path, ...] = ()
    library_root: Path | None = None
    require_complete_library: bool = False
    patch_only: bool = False


def pxr_available() -> bool:
    """Return True if OpenUSD (`pxr`) modules are importable."""
    try:
        from pxr import Sdf, UsdUtils  # noqa: F401

        return True
    except Exception:
        return False


def is_builtin_mdl(ref: str) -> bool:
    """Return True if `ref` refers to a built-in Omniverse/Isaac Sim MDL module."""
    norm = str(ref or "").strip().replace("\\", "/")
    if not norm:
        return False
    low = norm.lower().lstrip("./")
    if low in BUILTIN_MDL_ALLOWLIST:
        return True
    base = posixpath.basename(low)
    return base in BUILTIN_MDL_ALLOWLIST and "/" not in low


def is_uri_ref(ref: str) -> bool:
    """Return True for external/anonymous URI references (`http://`, `omniverse://`, `anon:`, etc.)."""
    s = str(ref or "").strip()
    return "://" in s or s.startswith(("anon:", "${", "$"))


def is_hardcoded_absolute_path(ref: str) -> bool:
    """Return True if a USD/MDL asset path is a hardcoded host/OS absolute path."""
    s = str(ref or "").strip()
    if not s or is_uri_ref(s):
        return False
    if _WINDOWS_ABS_RE.match(s):
        return True
    if s.startswith("/"):
        return True
    return any(s.startswith(prefix) for prefix in _FORBIDDEN_ABS_PREFIXES)


def is_valid_physics_size(size: object) -> bool:
    """Return True for valid 3D or planar-cloth extents: 3 finite non-negative numbers with >= 2 positive axes."""
    if not isinstance(size, list | tuple) or len(size) != 3:
        return False
    if not all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in size):
        return False
    return sum(v > 0 for v in size) >= 2


def is_auxiliary_zero_valid_map(name: str) -> bool:
    """Return True if filename denotes a non-albedo auxiliary PBR map where all-zero pixels are valid."""
    stem = Path(name).stem
    return bool(AUX_ZERO_VALID_MAP_RE.search(stem))


def extract_usda_asset_refs(text: str) -> list[str]:
    """Extract authored `@...@` asset paths from ASCII `.usda`/`.usd` text, ignoring comment lines."""
    refs: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        for match in _USDA_ASSET_RE.finditer(line):
            val = match.group(1).strip()
            if val:
                refs.append(val)
    return refs


def extract_mdl_texture_refs(text: str) -> list[str]:
    """Extract non-empty relative/absolute paths from `texture_2d("...")` calls in `.mdl` text."""
    refs: list[str] = []
    for match in _MDL_TEX2D_RE.finditer(text):
        val = match.group(1).strip()
        if val:
            refs.append(val)
    return refs


def scan_binary_usdc_hardcoded_abs(raw: bytes) -> list[str]:
    """Best-effort pure-CPU scan of `PXR-USDC` string tables for forbidden hardcoded absolute paths."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _BINARY_FORBIDDEN_ABS_RE.finditer(raw):
        text = match.group(0).decode("utf-8", errors="ignore").strip()
        if text and text not in seen:
            seen.add(text)
            found.append(text)
    return found


def _collect_sdf_layer_info(layer: Any) -> dict[str, Any]:
    """Inspect one `Sdf.Layer` directly to extract raw authored asset paths and shader signatures."""
    from pxr import Sdf

    raw_refs: list[str] = []
    has_preview_surface = False
    has_uv_texture = False
    has_mdl_surface = False
    has_omnipbr = False

    for sub in getattr(layer, "subLayerPaths", []) or []:
        if sub:
            raw_refs.append(str(sub))

    def _visit_prim(prim_spec: Any) -> None:
        nonlocal has_preview_surface, has_uv_texture, has_mdl_surface, has_omnipbr

        if prim_spec.hasReferences:
            for ref in prim_spec.referenceList.GetAddedOrExplicitItems():
                if ref.assetPath:
                    raw_refs.append(str(ref.assetPath))
        if prim_spec.hasPayloads:
            for payload in prim_spec.payloadList.GetAddedOrExplicitItems():
                if payload.assetPath:
                    raw_refs.append(str(payload.assetPath))

        for attr in prim_spec.attributes:
            name = attr.name
            if name == "outputs:mdl:surface":
                if list(attr.connectionPathList.GetAddedOrExplicitItems()):
                    has_mdl_surface = True
            val = attr.default
            if name == "info:id":
                if str(val) == "UsdPreviewSurface":
                    has_preview_surface = True
                elif str(val) == "UsdUVTexture":
                    has_uv_texture = True
            elif name == "info:mdl:sourceAsset":
                has_mdl_surface = True
                ap = val.path if isinstance(val, Sdf.AssetPath) else str(val or "")
                if "omnipbr" in ap.lower():
                    has_omnipbr = True

            if isinstance(val, Sdf.AssetPath):
                if val.path:
                    raw_refs.append(str(val.path))
            elif val is not None and not isinstance(val, str | bytes):
                try:
                    # Handles Sdf.AssetPathArray / VtArray of Sdf.AssetPath.
                    if len(val) > 0 and isinstance(val[0], Sdf.AssetPath):
                        for item in val:
                            if item.path:
                                raw_refs.append(str(item.path))
                except Exception:
                    pass

        for child in prim_spec.nameChildren:
            _visit_prim(child)

    pseudo_root = getattr(layer, "pseudoRoot", None)
    if pseudo_root is not None:
        for child in pseudo_root.nameChildren:
            _visit_prim(child)

    return {
        "raw_refs": raw_refs,
        "has_preview_surface": has_preview_surface,
        "has_uv_texture": has_uv_texture,
        "has_mdl_surface": has_mdl_surface,
        "has_omnipbr": has_omnipbr,
    }


def _inspect_usd_with_pxr(usd_path: Path) -> dict[str, Any]:
    """Inspect a USD/USDA/USDC/USDZ file using OpenUSD (`pxr`)."""
    from pxr import Sdf, UsdUtils

    info: dict[str, Any] = {
        "pxr_used": True,
        "open_error": None,
        "raw_refs": [],
        "layer_refs": [],  # list of (source_layer_id, raw_ref)
        "unresolved": [],
        "resolved_assets": [],
        "resolved_layers": [],
        "has_preview_surface": False,
        "has_uv_texture": False,
        "has_mdl_surface": False,
        "has_omnipbr": False,
    }
    try:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd_path)))
    except Exception as exc:
        info["open_error"] = f"{type(exc).__name__}: {exc}"
        return info

    info["resolved_assets"] = [str(a) for a in assets]
    info["resolved_layers"] = [str(layer.identifier) for layer in layers]
    info["unresolved"] = [str(u) for u in unresolved]

    seen_layers: set[str] = set()
    layer_list = list(layers)
    if not layer_list:
        root_layer = Sdf.Layer.FindOrOpen(str(usd_path))
        if root_layer is not None:
            layer_list.append(root_layer)

    for layer in layer_list:
        lid = str(layer.identifier)
        if lid in seen_layers:
            continue
        seen_layers.add(lid)
        linfo = _collect_sdf_layer_info(layer)
        for ref in linfo["raw_refs"]:
            info["raw_refs"].append(ref)
            info["layer_refs"].append((lid, ref))
        info["has_preview_surface"] = info["has_preview_surface"] or linfo["has_preview_surface"]
        info["has_uv_texture"] = info["has_uv_texture"] or linfo["has_uv_texture"]
        info["has_mdl_surface"] = info["has_mdl_surface"] or linfo["has_mdl_surface"]
        info["has_omnipbr"] = info["has_omnipbr"] or linfo["has_omnipbr"]

    return info


def _inspect_usd_cpu_fallback(usd_path: Path) -> dict[str, Any]:
    """Pure-CPU fallback USD/USDA/USDC/USDZ inspector when `pxr` is unavailable or disabled."""
    info: dict[str, Any] = {
        "pxr_used": False,
        "open_error": None,
        "raw_refs": [],
        "layer_refs": [],
        "unresolved": [],
        "resolved_assets": [],
        "resolved_layers": [str(usd_path)],
        "has_preview_surface": False,
        "has_uv_texture": False,
        "has_mdl_surface": False,
        "has_omnipbr": False,
    }
    ext = usd_path.suffix.lower()
    if ext == ".usdz":
        try:
            with zipfile.ZipFile(usd_path) as zf:
                names = set(zf.namelist())
                for name in sorted(names):
                    low = name.lower()
                    raw = zf.read(name)
                    if low.endswith((".usda", ".usd")):
                        if raw.startswith(b"#usda") or b"def " in raw[:2048]:
                            text = raw.decode("utf-8", errors="replace")
                            for ref in extract_usda_asset_refs(text):
                                info["raw_refs"].append(ref)
                                info["layer_refs"].append((f"{usd_path}[{name}]", ref))
                            if _USD_PREVIEW_SURFACE_RE.search(text):
                                info["has_preview_surface"] = True
                            if _USD_UV_TEXTURE_RE.search(text):
                                info["has_uv_texture"] = True
                            if _USD_MDL_SURFACE_RE.search(text):
                                info["has_mdl_surface"] = True
                            if "omnipbr.mdl" in text.lower():
                                info["has_omnipbr"] = True
                        elif raw.startswith(b"PXR-USDC"):
                            for abs_ref in scan_binary_usdc_hardcoded_abs(raw):
                                info["raw_refs"].append(abs_ref)
                                info["layer_refs"].append((f"{usd_path}[{name}]", abs_ref))
                            if b"UsdPreviewSurface" in raw:
                                info["has_preview_surface"] = True
                            if b"UsdUVTexture" in raw:
                                info["has_uv_texture"] = True
                            if b"OmniPBR.mdl" in raw or b"outputs:mdl:surface" in raw or b"info:mdl:sourceAsset" in raw:
                                info["has_mdl_surface"] = True
                            if b"OmniPBR.mdl" in raw:
                                info["has_omnipbr"] = True
                    elif low.endswith(".usdc"):
                        for abs_ref in scan_binary_usdc_hardcoded_abs(raw):
                            info["raw_refs"].append(abs_ref)
                            info["layer_refs"].append((f"{usd_path}[{name}]", abs_ref))
                        if b"UsdPreviewSurface" in raw:
                            info["has_preview_surface"] = True
                        if b"UsdUVTexture" in raw:
                            info["has_uv_texture"] = True
                        if b"OmniPBR.mdl" in raw or b"outputs:mdl:surface" in raw or b"info:mdl:sourceAsset" in raw:
                            info["has_mdl_surface"] = True
                        if b"OmniPBR.mdl" in raw:
                            info["has_omnipbr"] = True
        except (OSError, zipfile.BadZipFile) as exc:
            info["open_error"] = f"{type(exc).__name__}: {exc}"
        return info

    try:
        raw = usd_path.read_bytes()
    except OSError as exc:
        info["open_error"] = f"{type(exc).__name__}: {exc}"
        return info

    if raw.startswith(b"PXR-USDC"):
        for abs_ref in scan_binary_usdc_hardcoded_abs(raw):
            info["raw_refs"].append(abs_ref)
            info["layer_refs"].append((str(usd_path), abs_ref))
        if b"UsdPreviewSurface" in raw:
            info["has_preview_surface"] = True
        if b"UsdUVTexture" in raw:
            info["has_uv_texture"] = True
        if b"OmniPBR.mdl" in raw or b"outputs:mdl:surface" in raw or b"info:mdl:sourceAsset" in raw:
            info["has_mdl_surface"] = True
        if b"OmniPBR.mdl" in raw:
            info["has_omnipbr"] = True
        return info

    text = raw.decode("utf-8", errors="replace")
    for ref in extract_usda_asset_refs(text):
        info["raw_refs"].append(ref)
        info["layer_refs"].append((str(usd_path), ref))
    if _USD_PREVIEW_SURFACE_RE.search(text):
        info["has_preview_surface"] = True
    if _USD_UV_TEXTURE_RE.search(text):
        info["has_uv_texture"] = True
    if _USD_MDL_SURFACE_RE.search(text):
        info["has_mdl_surface"] = True
    if "omnipbr.mdl" in text.lower():
        info["has_omnipbr"] = True
    return info


def inspect_usd_file(usd_path: Path, *, use_pxr: bool) -> dict[str, Any]:
    """Inspect a USD file using `pxr` when enabled, or pure-CPU fallback otherwise."""
    if use_pxr:
        return _inspect_usd_with_pxr(usd_path)
    return _inspect_usd_cpu_fallback(usd_path)


def inspect_raster_image(source: Path | bytes, *, label: str) -> dict[str, Any]:
    """Inspect a raster image on disk or in-memory bytes for resolution and all-black RGB pixels."""
    try:
        if isinstance(source, bytes):
            im_ctx = Image.open(io.BytesIO(source))
        else:
            im_ctx = Image.open(source)
        with im_ctx as im:
            w, h = im.size
            mode = im.mode
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        return {
            "label": label,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    max_rgb = [int(rgb[..., c].max()) for c in range(3)] if rgb.size else [0, 0, 0]
    step = 4 if max(w, h) >= 512 else 1
    sub = rgb[::step, ::step].astype(np.float32) if rgb.size else rgb.astype(np.float32)
    mean_rgb = [round(float(sub[..., c].mean()), 2) for c in range(3)] if sub.size else [0.0, 0.0, 0.0]
    return {
        "label": label,
        "ok": True,
        "width": int(w),
        "height": int(h),
        "max_dim": int(max(w, h)),
        "mode": mode,
        "max_rgb": max_rgb,
        "mean_rgb": mean_rgb,
        "is_all_black": max(max_rgb) <= ALL_BLACK_MAX_RGB,
        "is_aux_zero_valid": is_auxiliary_zero_valid_map(label),
    }


def analyze_preview_image(preview_path: Path) -> dict[str, Any]:
    """Analyze a rendered preview (`preview/sim.png`) via HSV gating and `partnet_mobility.classify_rgb`."""
    try:
        with Image.open(preview_path) as im:
            w, h = im.size
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    if rgb.size == 0:
        return {"ok": False, "error": "empty_image"}

    rgb_f = rgb.astype(np.float32)
    whole_max = int(rgb.max())
    whole_mean = float(rgb_f.mean())
    whole_p95 = float(np.percentile(rgb_f, 95))
    whole_std = float(rgb_f.std())

    is_all_black = whole_max <= PREVIEW_BLACK_MAX_RGB or (
        whole_p95 <= PREVIEW_BLACK_P95_RGB and whole_mean <= PREVIEW_BLACK_MEAN_RGB
    )
    is_blank_uniform = whole_std < PREVIEW_BLANK_STD_RGB and not is_all_black

    # Estimate studio background from outer 8% border ring; fall back to full-image median like partnet_mobility.
    bh = max(1, h // 12)
    bw = max(1, w // 12)
    border = np.concatenate(
        [
            rgb_f[:bh, :, :].reshape(-1, 3),
            rgb_f[-bh:, :, :].reshape(-1, 3),
            rgb_f[:, :bw, :].reshape(-1, 3),
            rgb_f[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    flat = rgb_f.reshape(-1, 3)
    bg = np.median(border, axis=0)
    fg = flat[np.abs(flat - bg).sum(axis=1) > 45.0]
    if len(fg) < 64:
        bg_med = np.median(flat, axis=0)
        fg = flat[np.abs(flat - bg_med).sum(axis=1) > 60.0]
    if len(fg) < 64:
        fg = flat

    fg_01 = fg / 255.0
    max_c = fg_01.max(axis=1)
    min_c = fg_01.min(axis=1)
    delta = max_c - min_c
    sat = np.where(max_c > 1e-6, delta / np.maximum(max_c, 1e-6), 0.0)
    val = max_c

    s95 = float(np.percentile(sat, 95))
    v50 = float(np.percentile(val, 50))
    v95 = float(np.percentile(val, 95))
    fg_median_rgb = [round(float(v), 2) for v in np.median(fg, axis=0)]
    classified = partnet_mobility.classify_rgb(fg_median_rgb)

    return {
        "ok": True,
        "size": [int(w), int(h)],
        "whole_max_rgb": whole_max,
        "whole_mean_rgb": round(whole_mean, 2),
        "whole_p95_rgb": round(whole_p95, 2),
        "whole_std_rgb": round(whole_std, 2),
        "is_all_black": is_all_black,
        "is_blank_uniform": is_blank_uniform,
        "fg_pixels": int(len(fg)),
        "fg_median_rgb": fg_median_rgb,
        "classified_color": classified,
        "s95": round(s95, 4),
        "v50": round(v50, 4),
        "v95": round(v95, 4),
    }


def _collect_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, list | tuple):
        for item in obj:
            out.extend(_collect_strings(item))
    elif isinstance(obj, dict):
        for val in obj.values():
            out.extend(_collect_strings(val))
    return out


def _collect_description_texts(desc: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("names", "caption", "description"):
        if key in desc:
            texts.extend(_collect_strings(desc[key]))
    return texts


def _extract_chromatic_terms(texts: list[str]) -> list[str]:
    hits: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for m in _CHROMATIC_EN_RE.finditer(text):
            tok = m.group(0).lower()
            if tok not in seen:
                seen.add(tok)
                hits.append(tok)
        for m in _CHROMATIC_ZH_RE.finditer(text):
            tok = m.group(0)
            if tok not in seen:
                seen.add(tok)
                hits.append(tok)
    return hits


def _has_black_description(texts: list[str]) -> bool:
    return any(_BLACK_DESC_EN_RE.search(t) or _BLACK_DESC_ZH_RE.search(t) for t in texts)


def _has_bright_description(texts: list[str]) -> bool:
    return any(_BRIGHT_OR_COLOR_EN_RE.search(t) or _BRIGHT_OR_COLOR_ZH_RE.search(t) for t in texts)


def _is_sibling_scene_ref_unverified(
    ref: str,
    source_file: Path,
    target: AuditTarget,
    config: AuditConfig,
) -> bool:
    """Return True if a scene USD references `../<other_scene>/...` whose sibling dir is absent from a staging tree."""
    if target.asset_type != "scene" or config.require_complete_library:
        return False
    norm = ref.replace("\\", "/")
    if not norm.startswith("../"):
        return False
    room_root = target.path.parent
    try:
        resolved = (source_file.parent / norm).resolve()
        room_root_res = room_root.resolve()
    except OSError:
        return False
    if not resolved.is_relative_to(room_root_res):
        return False
    rel_from_room = resolved.relative_to(room_root_res).parts
    if not rel_from_room:
        return False
    sibling_name = rel_from_room[0]
    if sibling_name == target.path.name:
        return False
    # If the sibling directory actually exists in this tree, any missing file inside it IS a real ERROR.
    if (room_root / sibling_name).is_dir():
        return False
    # If `--library-root` is configured, check whether the file exists there; if missing there, it IS a real ERROR.
    if config.library_root is not None:
        lib_base = config.library_root / "Assets" / "Room"
        if not lib_base.is_dir():
            lib_base = config.library_root / "Room"
        if not lib_base.is_dir():
            lib_base = config.library_root
        if (lib_base / Path(*rel_from_room)).is_file():
            # Verified against library_root; caller will treat as resolved.
            return False
        if (lib_base / sibling_name).is_dir():
            return False
    return True


def _resolves_in_library_root(
    ref: str,
    source_file: Path,
    target: AuditTarget,
    config: AuditConfig,
) -> bool:
    """Check whether a sibling-scene relative reference resolves inside `--library-root`."""
    if config.library_root is None or target.asset_type != "scene":
        return False
    norm = ref.replace("\\", "/")
    if not norm.startswith("../"):
        return False
    room_root = target.path.parent
    try:
        resolved = (source_file.parent / norm).resolve()
        room_root_res = room_root.resolve()
    except OSError:
        return False
    if not resolved.is_relative_to(room_root_res):
        return False
    rel_from_room = resolved.relative_to(room_root_res).parts
    if not rel_from_room:
        return False
    lib_base = config.library_root / "Assets" / "Room"
    if not lib_base.is_dir():
        lib_base = config.library_root / "Room"
    if not lib_base.is_dir():
        lib_base = config.library_root
    return (lib_base / Path(*rel_from_room)).is_file()


def _parse_usdz_member_path(asset_str: str) -> tuple[str, str] | None:
    """Split `.../object.usdz[textures/foo.png]` into `(usdz_path, inner_member)`."""
    if "[" in asset_str and asset_str.endswith("]"):
        idx = asset_str.rfind("[")
        return asset_str[:idx], asset_str[idx + 1 : -1].replace("\\", "/").lstrip("./")
    return None


def _rel_display(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def _find_preview_and_thumb(target: AuditTarget, config: AuditConfig) -> tuple[Path | None, Path | None]:
    """Locate `preview/sim.png` and `thumbnail.png` inside the object dir or configured `--preview-root`s."""
    preview_candidates = [
        target.path / "preview" / "sim.png",
        target.path / "sim.png",
    ]
    thumb_candidates = [
        target.path / "thumbnail.png",
        target.path / "preview" / "thumbnail.png",
    ]
    for proot in config.preview_roots:
        preview_candidates.append(proot / target.asset_id / "preview" / "sim.png")
        preview_candidates.append(proot / target.asset_id / "sim.png")
        thumb_candidates.append(proot / target.asset_id / "thumbnail.png")
        thumb_candidates.append(proot / target.asset_id / "preview" / "thumbnail.png")

    preview = next((p for p in preview_candidates if p.is_file()), None)
    thumb = next((p for p in thumb_candidates if p.is_file()), None)
    return preview, thumb


def _is_preview_or_thumb_file(path: Path, asset_dir: Path) -> bool:
    rel = _rel_display(path, asset_dir).lower()
    parts = Path(rel).parts
    if parts and parts[0] == "preview":
        return True
    return len(parts) == 1 and parts[0] in PREVIEW_REL_FILENAMES


def audit_target(target: AuditTarget, config: AuditConfig) -> AssetAuditResult:
    """Run all applicable quality gate rules against a single object or scene directory."""
    use_pxr = pxr_available() if config.use_pxr is None else bool(config.use_pxr)
    issues: list[Issue] = []
    stats: dict[str, Any] = {}
    asset_dir = target.path

    all_files = sorted(p for p in asset_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in all_files)

    usd_files = sorted(p for p in all_files if p.suffix.lower() in USD_EXTS)
    mdl_files = sorted(p for p in all_files if p.suffix.lower() == ".mdl")
    disk_images = sorted(
        p for p in all_files if p.suffix.lower() in IMAGE_EXTS and not _is_preview_or_thumb_file(p, asset_dir)
    )

    seen_issue_keys: set[tuple[str, str, str | None]] = set()

    def add_issue(
        rule: str,
        code: str,
        severity: str,
        message: str,
        *,
        path: str | None = None,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        key = (code, message, path)
        if key in seen_issue_keys:
            return
        seen_issue_keys.add(key)
        issues.append(
            Issue(
                rule=rule,
                code=code,
                severity=severity,
                message=message,
                path=path,
                hint=hint,
                details=details or {},
            )
        )

    # ---- Load metadata.json / description.json (for objects) ----
    meta: dict[str, Any] | None = None
    desc: dict[str, Any] | None = None
    meta_path = asset_dir / "metadata.json"
    desc_path = asset_dir / "description.json"
    if target.asset_type == "object":
        if not meta_path.is_file():
            if not config.patch_only:
                add_issue(
                    "rule5_metadata_integrity",
                    "missing_metadata_json",
                    "ERROR",
                    "Missing required metadata.json",
                    path="metadata.json",
                )
        else:
            try:
                loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_meta, dict):
                    add_issue(
                        "rule5_metadata_integrity",
                        "invalid_metadata_json",
                        "ERROR",
                        "metadata.json root must be a JSON object",
                        path="metadata.json",
                    )
                else:
                    meta = loaded_meta
            except Exception as exc:
                add_issue(
                    "rule5_metadata_integrity",
                    "invalid_metadata_json",
                    "ERROR",
                    f"Invalid JSON in metadata.json: {exc}",
                    path="metadata.json",
                )

        if not desc_path.is_file():
            if not config.patch_only:
                add_issue(
                    "rule5_metadata_integrity",
                    "missing_description_json",
                    "ERROR",
                    "Missing required description.json",
                    path="description.json",
                )
        else:
            try:
                loaded_desc = json.loads(desc_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_desc, dict):
                    add_issue(
                        "rule5_metadata_integrity",
                        "invalid_description_json",
                        "ERROR",
                        "description.json root must be a JSON object",
                        path="description.json",
                    )
                else:
                    desc = loaded_desc
            except Exception as exc:
                add_issue(
                    "rule5_metadata_integrity",
                    "invalid_description_json",
                    "ERROR",
                    f"Invalid JSON in description.json: {exc}",
                    path="description.json",
                )

    # ---- Rule 1 & Rule 2 & Rule 3 (USD materials) + USDZ reference tracking ----
    pxr_actually_used = False
    dangling_found = False
    usdz_referenced_members: dict[Path, set[str]] = {}
    usdz_all_members: dict[Path, list[tuple[str, int]]] = {}

    for usd_path in usd_files:
        rel_usd = _rel_display(usd_path, asset_dir)
        uinfo = inspect_usd_file(usd_path, use_pxr=use_pxr)
        pxr_actually_used = pxr_actually_used or bool(uinfo["pxr_used"])

        if uinfo["open_error"]:
            add_issue(
                "rule1_dangling_refs",
                "usd_open_failed",
                "ERROR",
                f"Failed to inspect USD file {rel_usd}: {uinfo['open_error']}",
                path=rel_usd,
            )
            dangling_found = True
            continue

        # Collect zip namelist if .usdz
        usdz_names: set[str] | None = None
        if usd_path.suffix.lower() == ".usdz":
            try:
                with zipfile.ZipFile(usd_path) as zf:
                    members = [(zi.filename.replace("\\", "/").lstrip("./"), zi.file_size) for zi in zf.infolist()]
                usdz_all_members[usd_path] = members
                usdz_names = {m[0] for m in members}
                ref_set = usdz_referenced_members.setdefault(usd_path, set())
                for resolved in uinfo["resolved_assets"] + uinfo["resolved_layers"]:
                    parsed = _parse_usdz_member_path(resolved)
                    if parsed and Path(parsed[0]).resolve() == usd_path.resolve():
                        ref_set.add(parsed[1])
            except (OSError, zipfile.BadZipFile) as exc:
                add_issue(
                    "rule1_dangling_refs",
                    "invalid_usdz_archive",
                    "ERROR",
                    f"Corrupted USDZ archive {rel_usd}: {exc}",
                    path=rel_usd,
                )
                dangling_found = True
                continue

        # Inspect every raw authored asset reference from layers (catches Rule 2 abs paths + Rule 1 relative refs).
        checked_abs_for_file: set[str] = set()
        for src_layer_id, raw_ref in uinfo["layer_refs"]:
            if not raw_ref or is_uri_ref(raw_ref) or is_builtin_mdl(raw_ref):
                continue

            if is_hardcoded_absolute_path(raw_ref):
                checked_abs_for_file.add(raw_ref)
                add_issue(
                    "rule2_hardcoded_abs_paths",
                    "hardcoded_absolute_path",
                    "ERROR",
                    f"Hardcoded absolute path '{raw_ref}' in {rel_usd}",
                    path=rel_usd,
                    hint="Replace with a portable relative USD path (e.g. ./textures/... or ../<sibling>/...).",
                    details={"ref": raw_ref, "layer": src_layer_id},
                )
                continue

            # Resolve relative reference
            parsed_src = _parse_usdz_member_path(src_layer_id)
            in_usdz_root = (
                parsed_src is None and usdz_names is not None and Path(src_layer_id).resolve() == usd_path.resolve()
            )
            if (parsed_src is not None or in_usdz_root) and usdz_names is not None:
                inner_dir = posixpath.dirname(parsed_src[1]) if parsed_src is not None else ""
                norm_inner = posixpath.normpath(posixpath.join(inner_dir, raw_ref.replace("\\", "/"))).lstrip("./")
                usdz_referenced_members.setdefault(usd_path, set()).add(norm_inner)
                if norm_inner not in usdz_names and not (usd_path.parent / norm_inner).is_file():
                    add_issue(
                        "rule1_dangling_refs",
                        "dangling_reference",
                        "ERROR",
                        f"Dangling USDZ reference '{raw_ref}' (expected '{norm_inner}') in {rel_usd}",
                        path=rel_usd,
                        details={"ref": raw_ref, "expected": norm_inner},
                    )
                    dangling_found = True
            else:
                src_path = Path(src_layer_id) if Path(src_layer_id).is_file() else usd_path
                cand = src_path.parent / raw_ref.replace("\\", "/")
                if not cand.exists():
                    if _resolves_in_library_root(raw_ref, src_path, target, config):
                        continue
                    if _is_sibling_scene_ref_unverified(raw_ref, src_path, target, config):
                        add_issue(
                            "rule1_dangling_refs",
                            "unverified_sibling_scene_ref",
                            "WARNING",
                            f"Cross-scene relative reference '{raw_ref}' in {rel_usd} points to sibling room "
                            f"absent from this staging directory",
                            path=rel_usd,
                            hint="Pass --library-root <AssetsRoot> to verify sibling scene references, "
                            "or --require-complete-library to enforce as ERROR.",
                            details={"ref": raw_ref},
                        )
                    else:
                        add_issue(
                            "rule1_dangling_refs",
                            "dangling_reference",
                            "ERROR",
                            f"Dangling USD reference '{raw_ref}' in {rel_usd}",
                            path=rel_usd,
                            details={"ref": raw_ref},
                        )
                        dangling_found = True

        # Also check any additional unresolved paths reported by pxr ComputeAllDependencies.
        for unres in uinfo["unresolved"]:
            if not unres or is_uri_ref(unres) or is_builtin_mdl(unres):
                continue
            if unres in checked_abs_for_file:
                continue
            # Skip unresolved paths already handled as raw_ref (sibling scene or abs path).
            unres_norm = unres.replace("\\", "/")
            already_covered = False
            for src_layer_id, raw_ref in uinfo["layer_refs"]:
                if raw_ref == unres:
                    already_covered = True
                    break
                if not is_hardcoded_absolute_path(raw_ref) and not is_uri_ref(raw_ref):
                    src_path = Path(src_layer_id) if Path(src_layer_id).is_file() else usd_path
                    try:
                        cand_str = (src_path.parent / raw_ref.replace("\\", "/")).resolve().as_posix()
                    except OSError:
                        cand_str = ""
                    if cand_str == unres_norm or unres_norm.endswith("/" + raw_ref.replace("\\", "/").lstrip("./")):
                        already_covered = True
                        break
            if already_covered:
                continue
            if is_hardcoded_absolute_path(unres) and any(unres.startswith(p) for p in _FORBIDDEN_ABS_PREFIXES):
                # Note: ComputeAllDependencies expands relative refs to host absolute paths when unresolved;
                # only emit dangling_reference here unless it's not under asset_dir.
                pass
            add_issue(
                "rule1_dangling_refs",
                "dangling_reference",
                "ERROR",
                f"Unresolved USD dependency '{unres}' in {rel_usd}",
                path=rel_usd,
                details={"unresolved": unres},
            )
            dangling_found = True

        # Rule 3b: Pure UsdPreviewSurface without OmniPBR.mdl / MDL surface binding
        if uinfo["has_preview_surface"] and not uinfo["has_mdl_surface"]:
            # For scenes, only warn when textured UsdUVTexture is used (solid-color architectural walls are fine).
            if target.asset_type == "object" or uinfo["has_uv_texture"]:
                add_issue(
                    "rule3_black_tex_and_omnipbr",
                    "missing_omnipbr_mdl",
                    "WARNING",
                    f"{rel_usd} uses UsdPreviewSurface without OmniPBR.mdl / MDL surface binding",
                    path=rel_usd,
                    hint="Run scripts/objects/fix_objaverse_materials.py to bind OmniPBR.mdl and avoid "
                    "Isaac Sim 5.1 async JIT black-render races.",
                )

    # ---- Rule 1 & Rule 2 for standalone .mdl files on disk ----
    for mdl_path in mdl_files:
        rel_mdl = _rel_display(mdl_path, asset_dir)
        try:
            text = mdl_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            add_issue(
                "rule1_dangling_refs",
                "mdl_read_failed",
                "ERROR",
                f"Failed to read MDL file {rel_mdl}: {exc}",
                path=rel_mdl,
            )
            dangling_found = True
            continue
        for tex_ref in extract_mdl_texture_refs(text):
            if is_uri_ref(tex_ref):
                continue
            if is_hardcoded_absolute_path(tex_ref):
                add_issue(
                    "rule2_hardcoded_abs_paths",
                    "hardcoded_absolute_path",
                    "ERROR",
                    f"Hardcoded absolute texture path '{tex_ref}' in MDL {rel_mdl}",
                    path=rel_mdl,
                    details={"ref": tex_ref},
                )
                continue
            cand = mdl_path.parent / tex_ref.replace("\\", "/")
            if not cand.is_file():
                add_issue(
                    "rule1_dangling_refs",
                    "dangling_mdl_texture",
                    "ERROR",
                    f"Dangling MDL texture_2d reference '{tex_ref}' in {rel_mdl}",
                    path=rel_mdl,
                    details={"ref": tex_ref},
                )
                dangling_found = True

    # ---- Inspect .mdl and raster textures packed inside .usdz archives ----
    all_black_albedo_found = False
    usdz_texture_count = 0
    for usdz_path, members in usdz_all_members.items():
        rel_usdz = _rel_display(usdz_path, asset_dir)
        member_names = {m[0] for m in members}
        ref_set = usdz_referenced_members.setdefault(usdz_path, set())
        try:
            with zipfile.ZipFile(usdz_path) as zf:
                # First scan .mdl inside .usdz for texture_2d refs & track referenced textures.
                usdc_blobs: list[bytes] = []
                for name, _ in members:
                    low = name.lower()
                    if low.endswith(".mdl"):
                        text = zf.read(name).decode("utf-8", errors="replace")
                        inner_dir = posixpath.dirname(name)
                        for tex_ref in extract_mdl_texture_refs(text):
                            if is_uri_ref(tex_ref):
                                continue
                            if is_hardcoded_absolute_path(tex_ref):
                                add_issue(
                                    "rule2_hardcoded_abs_paths",
                                    "hardcoded_absolute_path",
                                    "ERROR",
                                    f"Hardcoded absolute texture path '{tex_ref}' in {rel_usdz}[{name}]",
                                    path=f"{rel_usdz}[{name}]",
                                    details={"ref": tex_ref},
                                )
                                continue
                            norm_inner = posixpath.normpath(
                                posixpath.join(inner_dir, tex_ref.replace("\\", "/"))
                            ).lstrip("./")
                            ref_set.add(norm_inner)
                            if norm_inner not in member_names and not (usdz_path.parent / norm_inner).is_file():
                                add_issue(
                                    "rule1_dangling_refs",
                                    "dangling_mdl_texture",
                                    "ERROR",
                                    f"Dangling MDL texture_2d reference '{tex_ref}' in {rel_usdz}[{name}]",
                                    path=f"{rel_usdz}[{name}]",
                                    details={"ref": tex_ref, "expected": norm_inner},
                                )
                                dangling_found = True
                    elif not pxr_actually_used and low.endswith((".usdc", ".usd")):
                        blob = zf.read(name)
                        if blob.startswith(b"PXR-USDC"):
                            usdc_blobs.append(blob)

                # Inspect raster images inside .usdz (Rule 3 all-black + Rule 6 resolution & unreferenced waste)
                unreferenced_entries: list[tuple[str, int]] = []
                for name, fsize in members:
                    ext = posixpath.splitext(name)[1].lower()
                    if ext not in IMAGE_EXTS:
                        continue
                    usdz_texture_count += 1
                    img_label = f"{rel_usdz}[{name}]"
                    img_info = inspect_raster_image(zf.read(name), label=img_label)
                    if not img_info["ok"]:
                        add_issue(
                            "rule3_black_tex_and_omnipbr",
                            "corrupt_texture_image",
                            "ERROR",
                            f"Unreadable texture image {img_label}: {img_info['error']}",
                            path=img_label,
                        )
                    else:
                        if img_info["is_all_black"] and not img_info["is_aux_zero_valid"]:
                            all_black_albedo_found = True
                            add_issue(
                                "rule3_black_tex_and_omnipbr",
                                "all_black_texture",
                                "ERROR",
                                f"All-black [0,0,0] source texture detected: {img_label}",
                                path=img_label,
                                details={
                                    "max_rgb": img_info["max_rgb"],
                                    "size": [img_info["width"], img_info["height"]],
                                },
                            )
                        if img_info["max_dim"] > config.max_tex_res:
                            add_issue(
                                "rule6_size_and_waste",
                                "oversized_texture_resolution",
                                "WARNING",
                                f"Texture {img_label} resolution {img_info['width']}x{img_info['height']} exceeds "
                                f"--max-tex-res ({config.max_tex_res}px)",
                                path=img_label,
                                hint=f"Run scripts/objects/optimize_assets.py optimize {asset_dir} --out <out> "
                                f"--max-tex-res {config.max_tex_res}",
                                details={"width": img_info["width"], "height": img_info["height"]},
                            )

                    # Unreferenced check inside .usdz: accurate when pxr parsed the stage, or when
                    # the archive only contains ASCII .usda/.mdl layers (binary PXR-USDC token tables
                    # may be LZ4-compressed, so skip unreferenced checks without pxr to avoid false alarms).
                    can_check_unreferenced = pxr_actually_used or not usdc_blobs
                    if can_check_unreferenced and name not in ref_set:
                        unreferenced_entries.append((name, fsize))

                if unreferenced_entries:
                    wasted_bytes = sum(sz for _, sz in unreferenced_entries)
                    add_issue(
                        "rule6_size_and_waste",
                        "unreferenced_usdz_texture",
                        "WARNING",
                        f"{rel_usdz} contains {len(unreferenced_entries)} unreferenced texture(s) "
                        f"({round(wasted_bytes / 1_000_000, 2)} MB): "
                        + ", ".join(n for n, _ in unreferenced_entries[:5]),
                        path=rel_usdz,
                        hint=f"Run scripts/objects/optimize_assets.py optimize {asset_dir} --out <out> "
                        "to prune unreferenced textures from the USDZ archive.",
                        details={
                            "unreferenced_files": [n for n, _ in unreferenced_entries],
                            "wasted_bytes": wasted_bytes,
                        },
                    )
        except (OSError, zipfile.BadZipFile) as exc:
            add_issue(
                "rule1_dangling_refs",
                "invalid_usdz_archive",
                "ERROR",
                f"Failed to read USDZ contents {rel_usdz}: {exc}",
                path=rel_usdz,
            )
            dangling_found = True

    # ---- Rule 3 & Rule 6 for disk raster textures ----
    for img_path in disk_images:
        rel_img = _rel_display(img_path, asset_dir)
        img_info = inspect_raster_image(img_path, label=rel_img)
        if not img_info["ok"]:
            add_issue(
                "rule3_black_tex_and_omnipbr",
                "corrupt_texture_image",
                "ERROR",
                f"Unreadable texture image {rel_img}: {img_info['error']}",
                path=rel_img,
            )
            continue
        if img_info["is_all_black"] and not img_info["is_aux_zero_valid"]:
            all_black_albedo_found = True
            add_issue(
                "rule3_black_tex_and_omnipbr",
                "all_black_texture",
                "ERROR",
                f"All-black [0,0,0] source texture detected: {rel_img}",
                path=rel_img,
                details={"max_rgb": img_info["max_rgb"], "size": [img_info["width"], img_info["height"]]},
            )
        if img_info["max_dim"] > config.max_tex_res:
            add_issue(
                "rule6_size_and_waste",
                "oversized_texture_resolution",
                "WARNING",
                f"Texture {rel_img} resolution {img_info['width']}x{img_info['height']} exceeds "
                f"--max-tex-res ({config.max_tex_res}px)",
                path=rel_img,
                hint=f"Run scripts/objects/optimize_assets.py optimize {asset_dir} --out <out> "
                f"--max-tex-res {config.max_tex_res}",
                details={"width": img_info["width"], "height": img_info["height"]},
            )

    # ---- Rule 1 (metadata.json declared textures) ----
    if meta is not None:
        all_usdz_member_names = {m[0] for members in usdz_all_members.values() for m in members}
        declared_lists: list[tuple[str, list[Any]]] = []
        for key in ("texture_refs", "textures", "missing_textures"):
            vals = meta.get(key)
            if isinstance(vals, list):
                declared_lists.append((key, vals))
        tex_audit = meta.get("texture_audit")
        if isinstance(tex_audit, dict) and isinstance(tex_audit.get("missing_textures"), list):
            declared_lists.append(("texture_audit.missing_textures", tex_audit["missing_textures"]))

        for field_name, vals in declared_lists:
            for item in vals:
                if not isinstance(item, str) or not item.strip():
                    continue
                ref = item.strip().replace("\\", "/")
                if is_uri_ref(ref) or is_builtin_mdl(ref):
                    continue
                if is_hardcoded_absolute_path(ref):
                    add_issue(
                        "rule2_hardcoded_abs_paths",
                        "hardcoded_absolute_path",
                        "ERROR",
                        f"Hardcoded absolute texture path '{ref}' in metadata.json ({field_name})",
                        path="metadata.json",
                        details={"field": field_name, "ref": ref},
                    )
                    continue
                norm = posixpath.normpath(ref).lstrip("./")
                exists_disk = (asset_dir / norm).is_file()
                exists_usdz = norm in all_usdz_member_names
                if not exists_disk and not exists_usdz:
                    add_issue(
                        "rule1_dangling_refs",
                        "dangling_metadata_texture",
                        "ERROR",
                        f"Texture '{ref}' declared in metadata.json ({field_name}) is missing",
                        path="metadata.json",
                        details={"field": field_name, "ref": ref},
                    )
                    dangling_found = True

        has_tex_declared = meta.get("has_textures") is True or (
            isinstance(meta.get("source"), dict) and meta["source"].get("has_textures") is True
        )
        if has_tex_declared and not disk_images and usdz_texture_count == 0:
            add_issue(
                "rule1_dangling_refs",
                "missing_declared_textures",
                "ERROR",
                "metadata.json declares has_textures=true but no texture files exist on disk or in USDZ",
                path="metadata.json",
            )
            dangling_found = True

    # ---- Rule 4: Preview render vs Caption semantic/color consistency (objects) ----
    if target.asset_type == "object":
        obj_kind = target.asset_id.split("/", 1)[0] if "/" in target.asset_id else ""
        desc_texts = _collect_description_texts(desc) if desc is not None else []

        # 4a. Rigid/* mislabeled as articulated / 可动 / 关节
        if obj_kind == "Rigid" and desc_texts:
            bad_hits: list[str] = []
            for text in desc_texts:
                m_en = _RIGID_ARTICULATED_EN_RE.search(text)
                if m_en:
                    bad_hits.append(m_en.group(0))
                m_zh = _RIGID_ARTICULATED_ZH_RE.search(text)
                if m_zh:
                    bad_hits.append(m_zh.group(0))
            if bad_hits:
                add_issue(
                    "rule4_preview_caption_consistency",
                    "rigid_mislabeled_articulated",
                    "ERROR",
                    f"Rigid object {target.asset_id} description.json contains articulated label(s): "
                    f"{sorted(set(bad_hits))}",
                    path="description.json",
                    details={"matched_terms": sorted(set(bad_hits))},
                )

        # 4b & 4c. Preview image discovery & HSV color consistency
        preview_path, thumb_path = _find_preview_and_thumb(target, config)
        if preview_path is None and thumb_path is not None:
            add_issue(
                "rule4_preview_caption_consistency",
                "upstream_thumb_only",
                "WARNING",
                "Only upstream thumbnail.png found without Isaac Sim rendered preview/sim.png",
                path=_rel_display(thumb_path, asset_dir),
                hint="Render preview/sim.png in Isaac Sim (check_object.py / check_articulation.py) to verify visuals.",
            )
        elif preview_path is not None:
            pstats = analyze_preview_image(preview_path)
            stats["preview"] = pstats
            rel_prev = _rel_display(preview_path, asset_dir)
            if not pstats.get("ok"):
                add_issue(
                    "rule4_preview_caption_consistency",
                    "corrupt_preview_image",
                    "ERROR",
                    f"Unreadable preview image {rel_prev}: {pstats.get('error')}",
                    path=rel_prev,
                )
            elif pstats["is_all_black"]:
                add_issue(
                    "rule4_preview_caption_consistency",
                    "preview_render_black",
                    "ERROR",
                    f"Preview render {rel_prev} is completely black "
                    f"(max_rgb={pstats['whole_max_rgb']}, p95={pstats['whole_p95_rgb']})",
                    path=rel_prev,
                    details=pstats,
                )
            elif pstats["is_blank_uniform"]:
                add_issue(
                    "rule4_preview_caption_consistency",
                    "preview_render_blank",
                    "ERROR",
                    f"Preview render {rel_prev} is blank/uniform (std_rgb={pstats['whole_std_rgb']})",
                    path=rel_prev,
                    details=pstats,
                )
            elif desc_texts:
                chromatic_terms = _extract_chromatic_terms(desc_texts)
                has_black_desc = _has_black_description(desc_texts)
                has_bright_desc = _has_bright_description(desc_texts)
                s95 = float(pstats["s95"])
                v50 = float(pstats["v50"])
                v95 = float(pstats["v95"])
                classified = str(pstats["classified_color"])

                is_dark_black_fg = v50 < PREVIEW_DARK_FG_V50 and v95 < PREVIEW_DARK_FG_V95 and s95 < 0.12
                if is_dark_black_fg and not has_black_desc and (chromatic_terms or has_bright_desc):
                    add_issue(
                        "rule4_preview_caption_consistency",
                        "preview_black_vs_caption_mismatch",
                        "ERROR",
                        f"Preview foreground renders jet-black (v50={v50:.3f}, v95={v95:.3f}, s95={s95:.3f}, "
                        f"class={classified!r}) while description.json describes chromatic/bright color(s): "
                        f"{chromatic_terms or ['bright/white']}",
                        path=rel_prev,
                        hint="Check for missing OmniPBR.mdl binding (fix_objaverse_materials.py) or all-black PNG.",
                        details={"preview": pstats, "caption_colors": chromatic_terms},
                    )
                elif s95 < PREVIEW_ACHROMATIC_S95 and classified in _ACHROMATIC_CLASSES and chromatic_terms:
                    add_issue(
                        "rule4_preview_caption_consistency",
                        "preview_achromatic_vs_chromatic_caption",
                        "WARNING",
                        f"Preview foreground is achromatic (s95={s95:.3f} < {PREVIEW_ACHROMATIC_S95}, "
                        f"class={classified!r}) while description.json claims chromatic color(s): {chromatic_terms}",
                        path=rel_prev,
                        hint="Verify colour labels with HSV gating (partnet_mobility.classify_rgb / object_names.py).",
                        details={"preview": pstats, "caption_colors": chromatic_terms},
                    )

    # ---- Rule 5: Metadata Integrity (objects) ----
    if target.asset_type == "object":
        size_valid = False
        if meta is not None:
            physics = meta.get("physics")
            size_val = physics.get("size") if isinstance(physics, dict) else None
            size_valid = is_valid_physics_size(size_val)
            if not size_valid:
                add_issue(
                    "rule5_metadata_integrity",
                    "invalid_physics_size",
                    "ERROR",
                    f"Invalid or missing metadata.json physics.size: {size_val!r} "
                    "(requires 3 finite non-negative numbers with >= 2 positive axes)",
                    path="metadata.json",
                    details={"physics_size": size_val},
                )

            if "runtime_ready" in meta:
                rr = meta["runtime_ready"]
                if not isinstance(rr, bool):
                    add_issue(
                        "rule5_metadata_integrity",
                        "invalid_runtime_ready_type",
                        "ERROR",
                        f"metadata.json runtime_ready must be boolean, got {type(rr).__name__}",
                        path="metadata.json",
                    )
                elif rr is False:
                    add_issue(
                        "rule5_metadata_integrity",
                        "runtime_ready_false",
                        "WARNING",
                        "metadata.json explicitly marks runtime_ready=false",
                        path="metadata.json",
                    )
                else:
                    # runtime_ready is True: must be consistent with textures, size, black albedo, and check.json
                    contradictions: list[str] = []
                    if dangling_found:
                        contradictions.append("missing_or_dangling_textures")
                    if not size_valid:
                        contradictions.append("invalid_physics_size")
                    if all_black_albedo_found:
                        contradictions.append("all_black_texture")
                    for chk_name in ("check.json", "basic_acceptance.json"):
                        chk_path = asset_dir / chk_name
                        if chk_path.is_file():
                            try:
                                chk = json.loads(chk_path.read_text(encoding="utf-8"))
                                if isinstance(chk, dict) and (chk.get("ok") is False or chk.get("passed") is False):
                                    contradictions.append(f"{chk_name}_failed")
                            except Exception:
                                pass
                    if contradictions:
                        add_issue(
                            "rule5_metadata_integrity",
                            "runtime_ready_inconsistent",
                            "ERROR",
                            f"metadata.json declares runtime_ready=true despite failing checks: {contradictions}",
                            path="metadata.json",
                            details={"contradictions": contradictions},
                        )

        if desc is not None:
            names_block = desc.get("names")
            if names_block is None:
                add_issue(
                    "rule5_metadata_integrity",
                    "missing_bilingual_names",
                    "WARNING",
                    "description.json is missing bilingual 'names' block",
                    path="description.json",
                    hint="Run scripts/objects/object_names.py apply <OBJECT_ROOT> after updating object_names.json.",
                )
            elif not isinstance(names_block, dict):
                add_issue(
                    "rule5_metadata_integrity",
                    "invalid_bilingual_names",
                    "ERROR",
                    "description.json 'names' must be a JSON object matching object_names.py schema",
                    path="description.json",
                )
            else:
                name_probs = object_names.problems({target.asset_id: names_block})
                if name_probs:
                    add_issue(
                        "rule5_metadata_integrity",
                        "invalid_bilingual_names",
                        "ERROR",
                        f"description.json 'names' fails object_names.py rules: {'; '.join(name_probs)}",
                        path="description.json",
                        details={"problems": name_probs},
                    )

    # ---- Rule 6: Single-object total size budget ----
    max_bytes = int(config.max_mb * 1_000_000)
    if target.asset_type == "object" and total_bytes > max_bytes:
        add_issue(
            "rule6_size_and_waste",
            "oversized_object",
            "WARNING",
            f"Object directory size {total_bytes / 1_000_000:.2f} MB exceeds --max-mb ({config.max_mb:.1f} MB)",
            hint=f"Run scripts/objects/optimize_assets.py optimize {asset_dir} --out <out> to compress asset.",
            details={"size_bytes": total_bytes, "max_bytes": max_bytes},
        )

    stats.update(
        {
            "usd_files": len(usd_files),
            "mdl_files": len(mdl_files),
            "disk_textures": len(disk_images),
            "usdz_textures": usdz_texture_count,
        }
    )

    return AssetAuditResult(
        asset_id=target.asset_id,
        asset_type=target.asset_type,
        namespace=target.namespace,
        path=str(asset_dir),
        size_bytes=total_bytes,
        pxr_used=pxr_actually_used,
        issues=issues,
        stats=stats,
    )


def _is_object_dir(path: Path) -> bool:
    """Return True if `path` looks like a leaf object asset directory (`<type>/<category>/<index>/`)."""
    if not path.is_dir():
        return False
    if (path / "metadata.json").is_file() or (path / "description.json").is_file():
        return True
    return any((path / fname).is_file() for fname in ("object.usd", "object.usda", "object.usdc", "object.usdz"))


def _infer_object_id_and_ns(obj_dir: Path) -> tuple[str, str | None]:
    parts = obj_dir.parts
    if len(parts) >= 3 and parts[-3] in OBJECT_KINDS:
        oid = "/".join(parts[-3:])
        ns = parts[-4] if len(parts) >= 4 else None
        return oid, ns
    if len(parts) >= 3 and parts[-1].isdigit():
        oid = "/".join(parts[-3:])
        ns = parts[-4] if len(parts) >= 4 else None
        return oid, ns
    return obj_dir.name, None


def _is_scene_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any(p.is_file() and p.suffix.lower() in USD_EXTS for p in path.iterdir()):
        return True
    usd_sub = path / "usd"
    return usd_sub.is_dir() and any(p.is_file() and p.suffix.lower() in USD_EXTS for p in usd_sub.iterdir())


def _scan_object_namespace_dir(ns_dir: Path, assets_root: Path | None) -> list[AuditTarget]:
    found: list[AuditTarget] = []
    ns = ns_dir.name
    for kind_dir in sorted(p for p in ns_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for cat_dir in sorted(p for p in kind_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for idx_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                if idx_dir.name.isdigit() or _is_object_dir(idx_dir):
                    oid = f"{kind_dir.name}/{cat_dir.name}/{idx_dir.name}"
                    found.append(
                        AuditTarget(
                            asset_id=oid,
                            asset_type="object",
                            path=idx_dir,
                            namespace=ns,
                            assets_root=assets_root,
                        )
                    )
    return found


def discover_targets(roots: list[Path], *, check_scenes: bool = False) -> list[AuditTarget]:
    """Discover object (and optionally scene) targets from arbitrary asset/staging/object/scene paths."""
    targets: list[AuditTarget] = []
    seen_paths: set[Path] = set()

    def _add(target: AuditTarget) -> None:
        res = target.path.resolve()
        if res not in seen_paths:
            seen_paths.add(res)
            targets.append(target)

    for raw_root in roots:
        root = Path(raw_root)
        if not root.exists():
            continue

        # 1. Staging or repo root containing Assets/
        assets_dir = root / "Assets" if (root / "Assets").is_dir() else root

        obj_container = assets_dir / "Object" if (assets_dir / "Object").is_dir() else None
        room_container = assets_dir / "Room" if (assets_dir / "Room").is_dir() else None

        if obj_container is not None:
            for ns_dir in sorted(p for p in obj_container.iterdir() if p.is_dir() and not p.name.startswith(".")):
                for tgt in _scan_object_namespace_dir(ns_dir, assets_dir):
                    _add(tgt)

        if check_scenes and room_container is not None:
            for sdir in sorted(p for p in room_container.iterdir() if p.is_dir() and not p.name.startswith(".")):
                if _is_scene_dir(sdir):
                    _add(
                        AuditTarget(
                            asset_id=f"Room/{sdir.name}",
                            asset_type="scene",
                            path=sdir,
                            namespace="Room",
                            assets_root=assets_dir,
                        )
                    )

        if obj_container is not None or room_container is not None:
            continue

        # 2. Direct single object directory
        if _is_object_dir(root):
            oid, ns = _infer_object_id_and_ns(root)
            _add(AuditTarget(asset_id=oid, asset_type="object", path=root, namespace=ns))
            continue

        # 3. Direct namespace directory (contains Rigid/, Articulation/, Deformable/, ...)
        child_dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")] if root.is_dir() else []
        if any(c.name in OBJECT_KINDS for c in child_dirs):
            for tgt in _scan_object_namespace_dir(root, root.parent.parent if root.parent.name == "Object" else None):
                _add(tgt)
            continue

        # 4. Direct Assets/Room directory (containing scene subdirs) or single scene directory
        if check_scenes or root.name == "Room" or root.parent.name == "Room":
            if _is_scene_dir(root):
                _add(AuditTarget(asset_id=f"Room/{root.name}", asset_type="scene", path=root, namespace="Room"))
                continue
            for sdir in sorted(child_dirs):
                if _is_scene_dir(sdir):
                    _add(AuditTarget(asset_id=f"Room/{sdir.name}", asset_type="scene", path=sdir, namespace="Room"))
            continue

    return sorted(targets, key=lambda t: (t.asset_type, t.namespace or "", t.asset_id, str(t.path)))


def audit_roots(roots: list[Path], config: AuditConfig) -> dict[str, Any]:
    """Audit all discovered objects and scenes under `roots` and return a structured JSON-ready report."""
    use_pxr = pxr_available() if config.use_pxr is None else bool(config.use_pxr)
    targets = discover_targets(roots, check_scenes=config.check_scenes)
    results = [audit_target(target, config) for target in targets]

    # Cross-object duplicate most-detailed name check (Rule 5, matching object_names.py uniqueness).
    by_last: dict[str, dict[str, list[tuple[AssetAuditResult, str]]]] = {"en": {}, "zh": {}}
    for res in results:
        if res.asset_type != "object":
            continue
        desc_path = Path(res.path) / "description.json"
        if not desc_path.is_file():
            continue
        try:
            desc = json.loads(desc_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        names = desc.get("names") if isinstance(desc, dict) else None
        if not isinstance(names, dict):
            continue
        sig = json.dumps(names, sort_keys=True, ensure_ascii=False)
        for lang in ("en", "zh"):
            items = names.get(lang)
            if isinstance(items, list) and len(items) == object_names.LEVELS and isinstance(items[-1], str):
                by_last[lang].setdefault(items[-1], []).append((res, sig))

    for lang, mapping in by_last.items():
        for detailed_name, entries in mapping.items():
            # Ignore exact-alias twin objects (identical full `names` block, e.g. Clutter + Articulation twins).
            distinct_sigs = {sig for _, sig in entries}
            if len(entries) > 1 and len(distinct_sigs) > 1:
                other_ids = [r.asset_id for r, _ in entries]
                for res, _ in entries:
                    res.issues.append(
                        Issue(
                            rule="rule5_metadata_integrity",
                            code="duplicate_detailed_name",
                            severity="WARNING",
                            message=f"Most-detailed {lang} name {detailed_name!r} is shared by {other_ids}",
                            path="description.json",
                            details={"lang": lang, "name": detailed_name, "asset_ids": other_ids},
                        )
                    )

    errors_by_code: Counter[str] = Counter()
    warnings_by_code: Counter[str] = Counter()
    errors_by_rule: Counter[str] = Counter()
    warnings_by_rule: Counter[str] = Counter()
    for res in results:
        for issue in res.issues:
            if issue.severity == "ERROR":
                errors_by_code[issue.code] += 1
                errors_by_rule[issue.rule] += 1
            else:
                warnings_by_code[issue.code] += 1
                warnings_by_rule[issue.rule] += 1

    total_errors = sum(res.error_count for res in results)
    total_warnings = sum(res.warning_count for res in results)
    passed = sum(1 for res in results if res.ok)
    strict_passed = sum(1 for res in results if res.strict_ok)

    return {
        "schema_version": SCHEMA_VERSION,
        "pxr_available": pxr_available(),
        "pxr_enabled": use_pxr,
        "roots": [str(Path(r)) for r in roots],
        "config": {
            "max_mb": config.max_mb,
            "max_tex_res": config.max_tex_res,
            "check_scenes": config.check_scenes,
            "strict": config.strict,
            "require_complete_library": config.require_complete_library,
            "patch_only": config.patch_only,
            "library_root": str(config.library_root) if config.library_root else None,
            "preview_roots": [str(p) for p in config.preview_roots],
        },
        "summary": {
            "total_targets": len(results),
            "objects_audited": sum(1 for r in results if r.asset_type == "object"),
            "scenes_audited": sum(1 for r in results if r.asset_type == "scene"),
            "passed": passed,
            "failed": len(results) - passed,
            "strict_passed": strict_passed,
            "strict_failed": len(results) - strict_passed,
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "gate_passed": (total_errors == 0 and total_warnings == 0) if config.strict else (total_errors == 0),
            "errors_by_code": dict(sorted(errors_by_code.items())),
            "warnings_by_code": dict(sorted(warnings_by_code.items())),
            "errors_by_rule": dict(sorted(errors_by_rule.items())),
            "warnings_by_rule": dict(sorted(warnings_by_rule.items())),
        },
        "results": [res.to_dict() for res in results],
    }


def format_text_report(report: dict[str, Any]) -> str:
    """Format an audit report into concise human-readable text."""
    s = report["summary"]
    lines = [
        f"Asset Library Quality Gate (pxr_enabled={report['pxr_enabled']})",
        f"Targets: {s['total_targets']} (objects={s['objects_audited']}, scenes={s['scenes_audited']}) | "
        f"PASS={s['passed']} FAIL={s['failed']} | ERRORS={s['total_errors']} WARNINGS={s['total_warnings']}",
    ]
    for res in report["results"]:
        status = "PASS" if res["ok"] else "FAIL"
        lines.append(
            f"  [{status}] {res['asset_type']} {res['asset_id']} "
            f"({res['size_mb']:.2f} MB, errors={res['error_count']}, warnings={res['warning_count']})"
        )
        for iss in res["issues"]:
            loc = f" ({iss['path']})" if iss.get("path") else ""
            lines.append(f"      - {iss['severity']} [{iss['code']}]{loc}: {iss['message']}")
            if iss.get("hint"):
                lines.append(f"        hint: {iss['hint']}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "roots",
        nargs="+",
        type=Path,
        help="Asset library root(s), staging root(s), namespace root(s), or individual object/scene directories",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write the JSON report")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any WARNING as well as ERROR")
    parser.add_argument("--check-scenes", action="store_true", help="Also audit scenes under Assets/Room/")
    parser.add_argument(
        "--max-mb",
        type=float,
        default=20.0,
        help="Maximum allowed single-object directory size in MB before warning (default: 20)",
    )
    parser.add_argument(
        "--max-tex-res",
        type=int,
        default=2048,
        help="Maximum allowed texture width/height in pixels before warning (default: 2048)",
    )
    parser.add_argument(
        "--preview-root",
        type=Path,
        action="append",
        default=[],
        help="Optional root directory containing <oid>/preview/sim.png (repeatable)",
    )
    parser.add_argument(
        "--library-root",
        type=Path,
        default=None,
        help="Optional base Assets/ root used to verify cross-scene sibling references in staging overlays",
    )
    parser.add_argument(
        "--require-complete-library",
        action="store_true",
        help="Treat missing sibling-scene references (../<other_room>/...) as ERROR instead of WARNING",
    )
    parser.add_argument(
        "--patch-only",
        action="store_true",
        help="Audit incremental patch overlays (e.g. description.json-only or metadata.json+textures/ patches) "
        "without reporting missing_metadata_json / missing_description_json for untouched sibling files",
    )
    parser.add_argument(
        "--no-pxr",
        action="store_true",
        help="Disable OpenUSD (pxr) enhancement and run in pure-CPU fallback mode",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = AuditConfig(
        max_mb=args.max_mb,
        max_tex_res=args.max_tex_res,
        check_scenes=args.check_scenes,
        strict=args.strict,
        use_pxr=False if args.no_pxr else None,
        preview_roots=tuple(args.preview_root),
        library_root=args.library_root,
        require_complete_library=args.require_complete_library,
        patch_only=args.patch_only,
    )
    report = audit_roots(args.roots, config)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_text_report(report))

    if report["summary"]["total_targets"] == 0:
        return 2
    return 0 if report["summary"]["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
