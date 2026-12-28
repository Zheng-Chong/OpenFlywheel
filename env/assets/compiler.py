"""Lazy backend asset compiler with content-addressed caching and atomic writes.

Converts legacy USD/USDZ assets into engine-native formats (e.g. URDF + visual OBJ/GLB +
CoACD convex-decomposed collision meshes for Genesis) on demand, caching under:
    <cache_dir>/<source_sha256[:24]>_<target_format>_<COMPILER_VERSION>/

Optional read-only compiled asset mirrors (configured via ``OFW_COMPILED_MIRROR_DIR``) are
checked first so repeated runs never recompile hot assets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from env.assets.manifest import AssetManifest, load_asset_manifest

COMPILER_VERSION = "v1"
CONTAINER_MIN_MASS = 0.25  # kg floor matching RigidObject cavity hardening for thin cups

DEFAULT_MIRROR_DIR = ""
TARGET_FORMAT_BY_BACKEND: dict[str, str] = {
    "genesis": "urdf",
    "mujoco": "mjcf",
    "isaacsim": "usd",
    "isaaclab_newton": "usd",
}


@dataclass(frozen=True)
class CompiledArtifact:
    path: str
    fmt: str
    cache_key: str
    cache_dir: str
    reused_cache: bool = False
    meta: dict[str, Any] | None = None


def _default_cache_dir() -> Path:
    explicit = os.environ.get("OFW_ASSET_COMPILE_CACHE")
    if explicit:
        return Path(explicit)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        xdg_path = Path(xdg) / "ofw-assets-compiled"
        try:
            xdg_path.mkdir(parents=True, exist_ok=True)
            if os.access(xdg_path, os.W_OK):
                return xdg_path
        except OSError:
            pass
    user = os.environ.get("USER") or "default"
    scratch = Path(f"/scratch/tmp/{user}/asset-compiled")
    if Path("/scratch/tmp").is_dir() and os.access("/scratch/tmp", os.W_OK):
        return scratch
    return Path.home() / ".cache" / "ofw-assets-compiled"


def _default_mirror_dir() -> Path | None:
    explicit = os.environ.get("OFW_ASSET_COMPILED_MIRROR")
    if explicit is not None:
        return Path(explicit) if explicit.strip() else None
    default = Path(DEFAULT_MIRROR_DIR)
    return default if default.is_dir() else None


def compute_source_sha256(path: str | Path) -> str:
    """Deterministic SHA-256 of a file, or of the sorted (relpath, size, sha256) manifest of a directory."""
    p = Path(path)
    h = hashlib.sha256()
    if p.is_file():
        with p.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        return h.hexdigest()
    if p.is_dir():
        for child in sorted(item for item in p.rglob("*") if item.is_file()):
            rel = child.relative_to(p).as_posix()
            sub = hashlib.sha256()
            with child.open("rb") as f:
                while chunk := f.read(1 << 20):
                    sub.update(chunk)
            h.update(f"{rel}:{child.stat().st_size}:{sub.hexdigest()}\n".encode())
        return h.hexdigest()
    raise FileNotFoundError(f"Asset source path does not exist: {p}")


def _effective_mass_kg(manifest: AssetManifest) -> float:
    raw = manifest.physics.get("mass")
    try:
        mass = float(raw) if raw is not None else 0.2
    except (TypeError, ValueError):
        mass = 0.2
    if mass <= 0.0:
        mass = 0.2
    if manifest.cavity:
        mass = max(mass, CONTAINER_MIN_MASS)
    return mass


def _write_asset_urdf(
    out_dir: Path,
    name: str,
    visual_mesh_name: str,
    collision_mesh_names: list[str],
    mass_kg: float,
    extents: tuple[float, float, float] = (0.1, 0.1, 0.1),
) -> Path:
    lx, ly, lz = (max(float(e), 0.01) for e in extents)
    ixx = max(1e-6, mass_kg * (ly * ly + lz * lz) / 12.0)
    iyy = max(1e-6, mass_kg * (lx * lx + lz * lz) / 12.0)
    izz = max(1e-6, mass_kg * (lx * lx + ly * ly) / 12.0)
    safe_name = xml_escape(name.replace("/", "_"))
    col_blocks = "\n".join(
        f'    <collision><geometry><mesh filename="{xml_escape(cname)}"/></geometry></collision>'
        for cname in collision_mesh_names
    )
    urdf = (
        '<?xml version="1.0"?>\n'
        f'<robot name="{safe_name}">\n'
        '  <link name="base_link">\n'
        "    <inertial>\n"
        f'      <mass value="{mass_kg:.6f}"/>\n'
        f'      <inertia ixx="{ixx:.8f}" ixy="0" ixz="0" iyy="{iyy:.8f}" iyz="0" izz="{izz:.8f}"/>\n'
        "    </inertial>\n"
        f'    <visual><geometry><mesh filename="{xml_escape(visual_mesh_name)}"/></geometry></visual>\n'
        f"{col_blocks}\n"
        "  </link>\n"
        "</robot>\n"
    )
    urdf_path = out_dir / "asset.urdf"
    urdf_path.write_text(urdf, encoding="utf-8")
    return urdf_path


def _export_usd_to_urdf_bundle(source_usd: Path, out_dir: Path, manifest: AssetManifest) -> tuple[Path, dict[str, Any]]:
    """Extract meshes from USD/USDZ into visual.obj + collision mesh(es) + asset.urdf.

    Lazy-imports ``pxr`` (and optionally ``trimesh`` / ``coacd``) so bare CPU hosts can still import this module.
    """
    try:
        from pxr import Usd, UsdGeom
    except ImportError as exc:
        raise RuntimeError(
            "USD lazy compilation requires `pxr` (install `usd-core` or run inside ofw-genesis-v1.sif / Isaac Sim)."
        ) from exc
    import numpy as np

    stage = Usd.Stage.Open(str(source_usd))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {source_usd}")
    xform_cache = UsdGeom.XformCache()
    all_verts: list[Any] = []
    all_faces: list[Any] = []
    v_offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not indices:
            continue
        mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.asarray(pts, dtype=np.float64) @ mat[:3, :3] + mat[3, :3]
        all_verts.append(world)
        cursor = 0
        for c in counts:
            face = indices[cursor : cursor + c]
            cursor += c
            for i in range(1, c - 1):
                all_faces.append([v_offset + face[0], v_offset + face[i], v_offset + face[i + 1]])
        v_offset += len(world)
    if not all_verts or not all_faces:
        raise RuntimeError(f"No renderable mesh triangles found in USD: {source_usd}")

    verts = np.concatenate(all_verts, axis=0)
    faces = np.asarray(all_faces, dtype=np.int64)
    # Honor USD stage unit scale and up-axis so compiled meshes match Isaac Sim (meters, Z-up).
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    if abs(meters_per_unit - 1.0) > 1e-6:
        verts = verts * meters_per_unit
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Z").upper()
    if up_axis == "Y":
        # Rotate +90 deg around X: (x, y, z)_Yup -> (x, -z, y)_Zup
        verts = np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], axis=-1)
    extents = tuple(float(x) for x in (verts.max(axis=0) - verts.min(axis=0)))

    visual_path = out_dir / "visual.obj"
    lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts]
    lines += [f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}" for f in faces]
    visual_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Best-effort concave container detection even when metadata.json omits explicit `cavity`.
    aid_lower = manifest.asset_id.lower()
    is_concave_container = bool(manifest.cavity) or any(
        tok in aid_lower for tok in ("tray", "cup", "mug", "bowl", "basket", "bin", "container", "bucket")
    )
    collision_names = ["collision.obj"]
    used_coacd = False
    if is_concave_container:
        try:
            import coacd
            import trimesh

            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            parts = coacd.run_coacd(coacd.Mesh(tm.vertices, tm.faces))
            if parts:
                collision_names = []
                for idx, (pv, pf) in enumerate(parts):
                    pname = f"collision_part_{idx:03d}.obj"
                    part_mesh = trimesh.Trimesh(vertices=pv, faces=pf, process=False)
                    part_mesh.export(str(out_dir / pname))
                    collision_names.append(pname)
                used_coacd = True
        except ImportError:
            used_coacd = False
    if not used_coacd:
        shutil.copy2(visual_path, out_dir / "collision.obj")

    mass_kg = _effective_mass_kg(manifest)
    urdf_path = _write_asset_urdf(out_dir, manifest.asset_id, visual_path.name, collision_names, mass_kg, extents)
    meta = {
        "compiler_version": COMPILER_VERSION,
        "source_usd": str(source_usd),
        "mass_kg": mass_kg,
        "cavity": bool(is_concave_container),
        "meters_per_unit": meters_per_unit,
        "up_axis": up_axis,
        "coacd_parts": len(collision_names) if used_coacd else 0,
        "extents_m": list(extents),
        "entrypoint": urdf_path.name,
        "format": "urdf",
    }
    return urdf_path, meta


def _check_existing_bundle(bundle_dir: Path, cache_key: str) -> CompiledArtifact | None:
    meta_file = bundle_dir / "compiled_meta.json"
    if not meta_file.is_file():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        entry = bundle_dir / meta["entrypoint"]
        if entry.is_file():
            return CompiledArtifact(
                path=str(entry),
                fmt=meta["format"],
                cache_key=cache_key,
                cache_dir=str(bundle_dir),
                reused_cache=True,
                meta=meta,
            )
    except (OSError, KeyError, ValueError):
        return None
    return None


def compile_asset_for_backend(
    asset_dir: str | Path,
    target_backend: str,
    *,
    cache_dir: str | Path | None = None,
    mirror_dir: str | Path | None = None,
    usd_exporter: Callable[[Path, Path, AssetManifest], tuple[Path, dict[str, Any]]] | None = None,
    manifest: AssetManifest | None = None,
) -> CompiledArtifact:
    """Ensure ``asset_dir`` has a compiled artifact compatible with ``target_backend``."""
    target_fmt = TARGET_FORMAT_BY_BACKEND.get(target_backend, "urdf")
    m = manifest or load_asset_manifest(asset_dir)

    # Zero-cost passthrough if the asset already carries a native file for target format.
    if native := m.first_path(target_fmt):
        return CompiledArtifact(
            path=native,
            fmt=target_fmt,
            cache_key="native",
            cache_dir=str(m.asset_dir),
            reused_cache=True,
            meta={"entrypoint": Path(native).name, "format": target_fmt, "native": True},
        )

    source_usd_str = m.first_path("usd")
    if not source_usd_str:
        raise FileNotFoundError(
            f"Asset {m.asset_id!r} in {m.asset_dir} has no {target_fmt!r} file and no USD source to compile from."
        )
    source_usd = Path(source_usd_str)
    src_sha = compute_source_sha256(source_usd)
    cache_key = f"{src_sha[:24]}_{target_fmt}_{COMPILER_VERSION}"

    mirror = Path(mirror_dir) if mirror_dir is not None else _default_mirror_dir()
    if mirror is not None:
        if hit := _check_existing_bundle(mirror / cache_key, cache_key):
            return hit

    local_root = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    local_root.mkdir(parents=True, exist_ok=True)
    target_dir = local_root / cache_key
    if hit := _check_existing_bundle(target_dir, cache_key):
        return hit

    lock_path = local_root / f".{cache_key}.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if hit := _check_existing_bundle(target_dir, cache_key):
            return hit
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{cache_key}.", dir=str(local_root)))
        try:
            exporter = usd_exporter or _export_usd_to_urdf_bundle
            entry_path, meta = exporter(source_usd, tmp_dir, m)
            meta = {**meta, "source_sha256": src_sha, "cache_key": cache_key}
            (tmp_dir / "compiled_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            if target_dir.exists():
                shutil.rmtree(target_dir)
            os.replace(tmp_dir, target_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
    final_entry = target_dir / meta["entrypoint"]
    return CompiledArtifact(
        path=str(final_entry),
        fmt=meta["format"],
        cache_key=cache_key,
        cache_dir=str(target_dir),
        reused_cache=False,
        meta=meta,
    )
