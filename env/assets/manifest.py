"""Backend-agnostic asset manifest definitions and discovery helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

MODEL_SUFFIXES: tuple[str, ...] = (
    ".usdz",
    ".usd",
    ".usda",
    ".usdc",
    ".glb",
    ".gltf",
    ".urdf",
    ".xml",
    ".obj",
)

FORMAT_BY_SUFFIX: dict[str, str] = {
    ".usdz": "usd",
    ".usd": "usd",
    ".usda": "usd",
    ".usdc": "usd",
    ".glb": "glb",
    ".gltf": "gltf",
    ".urdf": "urdf",
    ".xml": "mjcf",
    ".obj": "obj",
}


@dataclass(frozen=True)
class AssetFormatEntry:
    fmt: str  # "usd" | "glb" | "gltf" | "urdf" | "mjcf" | "obj"
    path: str
    source: str = "discovered"  # "manifest" | "discovered" | "compiled"


@dataclass(frozen=True)
class AssetManifest:
    asset_id: str
    asset_dir: str
    formats: dict[str, list[AssetFormatEntry]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    link_transforms: dict[str, Any] = field(default_factory=dict)
    physics: dict[str, Any] = field(default_factory=dict)
    cavity: Any = None
    body_joints: list[dict[str, Any]] = field(default_factory=list)

    def first_path(self, fmt: str) -> str | None:
        entries = self.formats.get(fmt) or []
        return entries[0].path if entries else None

    def available_formats(self) -> tuple[str, ...]:
        return tuple(sorted(self.formats.keys()))


@dataclass(frozen=True)
class ResolvedAsset:
    asset_id: str
    asset_dir: str
    backend: str
    path: str | None
    fmt: str | None
    compiled: bool = False
    cache_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def logical_object_id(section: str, category: str, index: int, library: str | None = None) -> str:
    base = f"{section}/{category}/{int(index):05d}"
    return f"{library}/{base}" if library else base


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _infer_asset_id(asset_dir: Path) -> str:
    parts = asset_dir.parts
    if len(parts) >= 3 and parts[-3] in ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid", "Clutter"):
        return "/".join(parts[-3:])
    if len(parts) >= 2 and parts[-2] == "Room":
        return f"Room/{parts[-1]}"
    return asset_dir.name


def load_asset_manifest(asset_dir: str | Path, *, asset_id: str | None = None) -> AssetManifest:
    """Load optional ``asset_manifest.json`` + ``metadata.json`` and discover model files in ``asset_dir``."""
    root = Path(asset_dir)
    manifest_doc = _load_json_dict(root / "asset_manifest.json")
    metadata = _load_json_dict(root / "metadata.json")
    resolved_id = asset_id or manifest_doc.get("asset_id") or _infer_asset_id(root)

    formats: dict[str, list[AssetFormatEntry]] = {}
    seen_paths: set[str] = set()

    # 1. Explicit declarations from asset_manifest.json
    declared = manifest_doc.get("formats")
    if isinstance(declared, dict):
        for fmt_name, spec in declared.items():
            rel_list = [spec] if isinstance(spec, str) else list(spec) if isinstance(spec, list) else []
            for rel in rel_list:
                if not isinstance(rel, str) or not rel.strip():
                    continue
                candidate = (root / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
                if candidate.is_file():
                    pstr = str(candidate)
                    if pstr not in seen_paths:
                        seen_paths.add(pstr)
                        formats.setdefault(fmt_name.lower(), []).append(
                            AssetFormatEntry(fmt=fmt_name.lower(), path=pstr, source="manifest")
                        )

    # 2. Auto-discover top-level canonical model files (deterministic preference order)
    if root.is_dir():
        preferred_names = (
            "object.usdz",
            "object.usd",
            "object.usda",
            "object.usdc",
            "object.xml",
            "asset.xml",
            "object.urdf",
            "asset.urdf",
            "object.glb",
            "object.gltf",
            "object.obj",
        )
        ordered: list[Path] = []
        seen_names: set[str] = set()
        for name in preferred_names:
            p = root / name
            if p.is_file():
                ordered.append(p)
                seen_names.add(name)
        for p in sorted(root.iterdir(), key=lambda item: item.name):
            if p.name in seen_names or not p.is_file():
                continue
            if p.suffix.lower() in MODEL_SUFFIXES:
                ordered.append(p)
        for p in ordered:
            fmt = FORMAT_BY_SUFFIX.get(p.suffix.lower())
            pstr = str(p)
            if fmt and pstr not in seen_paths:
                seen_paths.add(pstr)
                formats.setdefault(fmt, []).append(AssetFormatEntry(fmt=fmt, path=pstr, source="discovered"))

    physics = metadata.get("physics") if isinstance(metadata.get("physics"), dict) else {}
    if isinstance(manifest_doc.get("physics"), dict):
        physics = {**physics, **manifest_doc["physics"]}

    link_transforms = metadata.get("link_transforms") if isinstance(metadata.get("link_transforms"), dict) else {}
    if isinstance(manifest_doc.get("link_transforms"), dict):
        link_transforms = {**link_transforms, **manifest_doc["link_transforms"]}

    cavity = physics.get("cavity")
    if cavity is None:
        cavity = metadata.get("cavity")

    body_joints = metadata.get("body_joints") if isinstance(metadata.get("body_joints"), list) else []

    return AssetManifest(
        asset_id=str(resolved_id),
        asset_dir=str(root),
        formats=formats,
        metadata=metadata,
        link_transforms=link_transforms,
        physics=physics,
        cavity=cavity,
        body_joints=body_joints,
    )
