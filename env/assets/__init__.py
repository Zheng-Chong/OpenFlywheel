"""Backend-agnostic logical asset layer (manifest, lazy compiler, and resolver)."""

from env.assets.compiler import COMPILER_VERSION, CONTAINER_MIN_MASS, compile_asset_for_backend, compute_source_sha256
from env.assets.manifest import (
    MODEL_SUFFIXES,
    AssetFormatEntry,
    AssetManifest,
    ResolvedAsset,
    load_asset_manifest,
    logical_object_id,
)
from env.assets.resolver import AssetResolver

__all__ = [
    "AssetFormatEntry",
    "AssetManifest",
    "AssetResolver",
    "COMPILER_VERSION",
    "CONTAINER_MIN_MASS",
    "MODEL_SUFFIXES",
    "ResolvedAsset",
    "compile_asset_for_backend",
    "compute_source_sha256",
    "load_asset_manifest",
    "logical_object_id",
]
