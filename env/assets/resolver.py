"""Backend-agnostic AssetResolver mapping logical asset dirs to engine-native files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from env import sim_backend
from env.assets.compiler import compile_asset_for_backend
from env.assets.manifest import AssetManifest, ResolvedAsset, load_asset_manifest

FORMAT_PREFERENCE: dict[str, tuple[str, ...]] = {
    sim_backend.ISAACSIM: ("usd",),
    sim_backend.ISAACLAB_NEWTON: ("usd",),
    sim_backend.MUJOCO: ("mjcf", "urdf", "usd"),
    sim_backend.GENESIS: ("urdf", "glb", "gltf", "obj"),
}


class AssetResolver:
    """Resolves object and room directories to the best format for a given simulation backend."""

    def __init__(
        self,
        backend: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        mirror_dir: str | Path | None = None,
        auto_compile: bool = True,
        usd_exporter: Callable[[Path, Path, AssetManifest], tuple[Path, dict[str, Any]]] | None = None,
    ):
        self.backend = sim_backend.validate(backend or sim_backend.current())
        self.cache_dir = cache_dir
        self.mirror_dir = mirror_dir
        self.auto_compile = auto_compile
        self.usd_exporter = usd_exporter
        self.supported_formats: tuple[str, ...] = FORMAT_PREFERENCE.get(self.backend, ("usd",))

    def _resolve_dir(self, asset_dir: str | Path, *, allow_missing: bool = False) -> ResolvedAsset:
        manifest = load_asset_manifest(asset_dir)
        for fmt in self.supported_formats:
            if path := manifest.first_path(fmt):
                return ResolvedAsset(
                    asset_id=manifest.asset_id,
                    asset_dir=manifest.asset_dir,
                    backend=self.backend,
                    path=path,
                    fmt=fmt,
                    compiled=False,
                    metadata=manifest.metadata,
                )
        if self.auto_compile and "usd" not in self.supported_formats and manifest.first_path("usd"):
            artifact = compile_asset_for_backend(
                manifest.asset_dir,
                self.backend,
                cache_dir=self.cache_dir,
                mirror_dir=self.mirror_dir,
                usd_exporter=self.usd_exporter,
                manifest=manifest,
            )
            return ResolvedAsset(
                asset_id=manifest.asset_id,
                asset_dir=manifest.asset_dir,
                backend=self.backend,
                path=artifact.path,
                fmt=artifact.fmt,
                compiled=True,
                cache_key=artifact.cache_key,
                metadata=manifest.metadata,
            )
        if allow_missing:
            # Fall back to USD path string if present on metadata/disk, or None.
            fallback_usd = manifest.first_path("usd")
            return ResolvedAsset(
                asset_id=manifest.asset_id,
                asset_dir=manifest.asset_dir,
                backend=self.backend,
                path=fallback_usd,
                fmt="usd" if fallback_usd else None,
                compiled=False,
                metadata=manifest.metadata,
            )
        raise FileNotFoundError(
            f"No asset format among {self.supported_formats} found in {manifest.asset_dir} "
            f"for backend {self.backend!r} (available: {manifest.available_formats()})"
        )

    def resolve_object(self, obj_dir: str | Path, *, allow_missing: bool = False) -> ResolvedAsset:
        return self._resolve_dir(obj_dir, allow_missing=allow_missing)

    def resolve_room(self, room_dir: str | Path, *, allow_missing: bool = False) -> ResolvedAsset:
        return self._resolve_dir(room_dir, allow_missing=allow_missing)
