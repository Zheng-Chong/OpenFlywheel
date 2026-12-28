"""Native C++17 zero-GIL acceleration package for OpenFlywheel.

Exposes:
- Compiled Python/NumPy C-API extension ``_ofw_kin_geom`` (batch URDF FK, analytical
  geometric-Jacobian DLS/LM bounded IK, AABB-BVH closest-point / SDF queries).
- Standalone multi-threaded CLI ``ofw-hash`` (streaming SHA-256, manifest verification,
  JPEG structural precheck, single-pass mirror pull, parallel hardlink tree).

All callers retain pure-Python/NumPy fallbacks if native artifacts have not yet been
compiled on a host (run ``bash scripts/build_native.sh`` to build in ~1 second).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

try:
    from . import _ofw_kin_geom as _ext

    HAS_NATIVE_KIN_GEOM = True
    urdf_fk_batch = _ext.urdf_fk_batch
    solve_dls_ik_batch = _ext.solve_dls_ik_batch
    bvh_build = _ext.bvh_build
    bvh_query = _ext.bvh_query
    points_to_triangles_dist = _ext.points_to_triangles_dist
except Exception:  # pragma: no cover - fallback when .so not built
    _ext = None
    HAS_NATIVE_KIN_GEOM = False
    urdf_fk_batch = None
    solve_dls_ik_batch = None
    bvh_build = None
    bvh_query = None
    points_to_triangles_dist = None

_PKG_DIR = Path(__file__).resolve().parent


def find_ofw_hash_bin() -> str | None:
    """Locate the compiled ``ofw-hash`` CLI binary if available and executable."""
    if os.environ.get("OFW_DISABLE_NATIVE_HASH", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_bin = os.environ.get("OFW_HASH_BIN", "").strip()
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    local_bin = _PKG_DIR / "bin" / "ofw-hash"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    found = shutil.which("ofw-hash")
    if found and os.access(found, os.X_OK):
        return found
    return None


def native_sha256_dir(
    root: Path | str,
    *,
    exclude_names: tuple[str, ...] = ("sha256.json",),
    workers: int | None = None,
) -> dict[str, str] | None:
    """Compute ``{rel_posix_path: sha256_hex}`` via ``ofw-hash sha256`` if available, else None."""
    bin_path = find_ofw_hash_bin()
    if not bin_path:
        return None
    root_p = Path(root)
    cmd = [bin_path, "sha256", "--json", "--relative-to", str(root_p)]
    if workers and workers > 0:
        cmd.extend(["--workers", str(int(workers))])
    for ex in exclude_names:
        cmd.extend(["--exclude-name", ex])
    cmd.append(str(root_p))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        doc = json.loads(proc.stdout)
        files = doc.get("files")
        return files if isinstance(files, dict) else None
    except (OSError, ValueError):
        return None


def native_verify_manifest(
    manifest_path: Path | str,
    root: Path | str,
    *,
    workers: int | None = None,
) -> dict[str, Any] | None:
    """Verify a ``sha256.json`` manifest via ``ofw-hash verify`` if available, else None."""
    bin_path = find_ofw_hash_bin()
    if not bin_path:
        return None
    cmd = [bin_path, "verify", "--manifest", str(manifest_path), "--root", str(root), "--json"]
    if workers and workers > 0:
        cmd.extend(["--workers", str(int(workers))])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode not in (0, 1) or not proc.stdout:
            return None
        doc = json.loads(proc.stdout)
        return doc if isinstance(doc, dict) and "ok" in doc else None
    except (OSError, ValueError):
        return None


def native_pull_mirror(
    mirror_dir: Path | str,
    blobs_dir: Path | str,
    shas: list[str],
    *,
    workers: int | None = None,
) -> dict[str, Any] | None:
    """Stream-copy & SHA-256 verify mirror blobs in parallel via ``ofw-hash pull-mirror``."""
    bin_path = find_ofw_hash_bin()
    if not bin_path or not shas:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", prefix="ofw-shas-", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write("\n".join(shas) + "\n")
            tmp_path = tf.name
        cmd = [
            bin_path,
            "pull-mirror",
            "--mirror",
            str(mirror_dir),
            "--blobs",
            str(blobs_dir),
            "--shas-file",
            tmp_path,
            "--json",
        ]
        if workers and workers > 0:
            cmd.extend(["--workers", str(int(workers))])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        doc = json.loads(proc.stdout)
        return doc if isinstance(doc, dict) and "missing" in doc else None
    except (OSError, ValueError):
        return None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


__all__ = [
    "HAS_NATIVE_KIN_GEOM",
    "bvh_build",
    "bvh_query",
    "find_ofw_hash_bin",
    "native_pull_mirror",
    "native_sha256_dir",
    "native_verify_manifest",
    "points_to_triangles_dist",
    "solve_dls_ik_batch",
    "urdf_fk_batch",
]
