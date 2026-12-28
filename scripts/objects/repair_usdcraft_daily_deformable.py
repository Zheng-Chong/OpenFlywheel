#!/usr/bin/env python3
"""Audit and repair missing textures, 3D bounding-box `size`, and `runtime_ready` metadata for
`Deformable/usdcraft_daily_*` assets imported from `nvidia/USDCraft-Daily-10K`.

Why this tool exists:
  - The initial `nvidia/USDCraft-Daily-10K` deformable intake copied `physx/model.usdc` -> `object.usdc`
    without copying `physx/textures/*` -> `textures/*`, leaving textured deformables with unresolved
    `./textures/*.png` references (rendering as untextured white models) and missing `physics.size`.
  - This tool:
      1. Inspects `object.usdc` / `object.usda` via `pxr` (or ASCII `.usda` fallback) to list all
         referenced texture paths, unresolved dependencies, and world-space 3D bbox `size: [dx, dy, dz]`.
      2. Fetches missing `physx/textures/*` from a local mirror (`--local-source`) or Hugging Face
         (`--hf-endpoint`, e.g. `https://huggingface.co` or `https://hf-mirror.com`), places each file
         at the exact relative path referenced by USD (e.g. `textures/<name>.png`), and re-verifies
         zero unresolved dependencies.
      3. Atomically updates `metadata.json` with accurate `physics.size`, `geometry.aligned_bbox`,
         `texture_audit`, and conservative/accurate `runtime_ready`.

Usage:
  python3 scripts/objects/repair_usdcraft_daily_deformable.py \\
      --root Assets/Object/RoboDojo \\
      --hf-endpoint https://hf-mirror.com \\
      --objects Deformable/usdcraft_daily_abaya/00001 \\
      --report /tmp/repair_report.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import posixpath
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HF_DATASET = "nvidia/USDCraft-Daily-10K"
DEFAULT_REVISION = "e0ea60db29f6b41b7a89e2e029eadaefdc95aae9"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
USER_AGENT = "curl/8.0"
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
TEXTURE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff", ".webp", ".ktx2", ".dds", ".hdr", ".mdl"}
)
_USDA_ASSET_RE = re.compile(r"@([^@\r\n]+)@")
_USDA_EXTENT_RE = re.compile(
    r"extent\s*=\s*\[\s*\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\s*,\s*"
    r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\s*\]"
)


def hf_endpoint(endpoint: str | None = None) -> str:
    raw = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).strip()
    return (raw or DEFAULT_HF_ENDPOINT).rstrip("/")


def is_valid_size(size: object) -> bool:
    """True for valid 3D or planar-cloth extents: 3 finite non-negative numbers with >= 2 positive axes."""
    if not isinstance(size, list | tuple) or len(size) != 3:
        return False
    if not all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in size):
        return False
    return sum(v > 0 for v in size) >= 2


def normalize_texture_relpath(raw_path: str) -> str:
    """Normalize a USD relative texture path (e.g. `./textures/a.png` -> `textures/a.png`).

    Raises ValueError on absolute paths, URIs, or parent traversal (`..`).
    """
    text = str(raw_path or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("empty texture path")
    if "://" in text or text.startswith(("/", "$")):
        raise ValueError(f"non-relative texture path not allowed: {raw_path!r}")
    norm = posixpath.normpath(text)
    if norm in (".", "..") or norm.startswith("../") or norm.startswith("/"):
        raise ValueError(f"unsafe relative texture path: {raw_path!r}")
    return norm


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict) -> None:
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    atomic_write_bytes(path, raw)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def http_get(
    url: str,
    *,
    attempts: int = 6,
    timeout: float = 90.0,
    backoff: float = 2.0,
    sleep_fn=time.sleep,
) -> bytes:
    last_err: Exception | None = None
    for idx in range(max(1, attempts)):
        retry_after: float | None = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                expected_len = resp.headers.get("Content-Length") if resp.headers else None
                data = resp.read()
                if expected_len is not None:
                    try:
                        exp = int(expected_len)
                    except ValueError:
                        exp = -1
                    if exp >= 0 and len(data) != exp:
                        raise OSError(f"truncated response: got {len(data)} of {exp} bytes")
                head = data[:64].lstrip().lower()
                if head.startswith((b"<!doctype html", b"<html")):
                    raise OSError("unexpected HTML error page payload")
                return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in RETRYABLE_HTTP_CODES or idx + 1 >= attempts:
                raise
            ra = exc.headers.get("Retry-After") if exc.headers else None
            if ra:
                try:
                    retry_after = min(max(float(ra), 1.0), 60.0)
                except ValueError:
                    retry_after = None
        except Exception as exc:
            last_err = exc
            if idx + 1 >= attempts:
                raise
        delay = retry_after if retry_after is not None else min(backoff**idx, 30.0)
        sleep_fn(delay)
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def load_hf_manifest_by_sha(
    *,
    manifest_csv: Path | None = None,
    revision: str = DEFAULT_REVISION,
    endpoint: str | None = None,
    http_get_fn=http_get,
) -> dict[str, dict]:
    if manifest_csv is not None and Path(manifest_csv).is_file():
        text = Path(manifest_csv).read_text(encoding="utf-8")
    else:
        url = f"{hf_endpoint(endpoint)}/datasets/{HF_DATASET}/resolve/{revision}/manifest.csv"
        text = http_get_fn(url).decode("utf-8")
    by_sha: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(text)):
        sha = (row.get("physx_sha256") or "").strip().lower()
        if sha:
            by_sha[sha] = row
    return by_sha


def _pxr_available() -> bool:
    try:
        from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils  # noqa: F401

        return True
    except Exception:
        return False


def _inspect_usda_fallback(usd_path: Path) -> dict:
    """Pure-stdlib fallback for ASCII `#usda` files (used in CPU tests or environments without `pxr`)."""
    raw = usd_path.read_bytes()
    if not raw.startswith(b"#usda"):
        return {
            "ok": False,
            "error": "pxr_unavailable_for_binary_usd",
            "texture_refs": [],
            "missing_textures": [],
            "unresolved_dependencies": [],
            "size_m": None,
            "bbox_min_m": None,
            "bbox_max_m": None,
            "up_axis": None,
            "meters_per_unit": None,
        }
    text = raw.decode("utf-8", errors="replace")
    mpu_match = re.search(r"metersPerUnit\s*=\s*([0-9.eE+-]+)", text)
    mpu = float(mpu_match.group(1)) if mpu_match else 1.0
    up_match = re.search(r'upAxis\s*=\s*"([XYZ])"', text)
    up_axis = up_match.group(1) if up_match else "Z"

    tex_refs: list[str] = []
    missing: list[str] = []
    unresolved: list[str] = []
    for match in _USDA_ASSET_RE.finditer(text):
        raw_ref = match.group(1).strip()
        if not raw_ref or "://" in raw_ref or raw_ref.startswith(("/", "$")):
            continue
        ext = posixpath.splitext(raw_ref)[1].lower()
        if ext not in TEXTURE_SUFFIXES:
            continue
        try:
            norm = normalize_texture_relpath(raw_ref)
        except ValueError:
            unresolved.append(raw_ref)
            continue
        tex_refs.append(norm)
        if not (usd_path.parent / norm).is_file():
            missing.append(norm)
            unresolved.append(norm)

    size_m = None
    bbox_min_m = None
    bbox_max_m = None
    ext_match = _USDA_EXTENT_RE.search(text)
    if ext_match:
        vals = [float(ext_match.group(i)) * mpu for i in range(1, 7)]
        lo, hi = vals[:3], vals[3:]
        bbox_min_m = [round(v, 5) for v in lo]
        bbox_max_m = [round(v, 5) for v in hi]
        size_m = [round(hi[i] - lo[i], 5) for i in range(3)]

    return {
        "ok": True,
        "error": None,
        "texture_refs": sorted(set(tex_refs)),
        "missing_textures": sorted(set(missing)),
        "unresolved_dependencies": sorted(set(unresolved)),
        "size_m": size_m,
        "bbox_min_m": bbox_min_m,
        "bbox_max_m": bbox_max_m,
        "up_axis": up_axis,
        "meters_per_unit": mpu,
    }


def inspect_usd_file(usd_path: Path, *, use_pxr: bool | None = None) -> dict:
    """Inspect a USD file for external texture references, unresolved dependencies, and aligned 3D BBox."""
    usd_path = Path(usd_path)
    if not usd_path.is_file():
        return {
            "ok": False,
            "error": f"missing_usd:{usd_path}",
            "texture_refs": [],
            "missing_textures": [],
            "unresolved_dependencies": [],
            "size_m": None,
            "bbox_min_m": None,
            "bbox_max_m": None,
            "up_axis": None,
            "meters_per_unit": None,
        }
    should_pxr = _pxr_available() if use_pxr is None else use_pxr
    if not should_pxr:
        return _inspect_usda_fallback(usd_path)

    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return {
            "ok": False,
            "error": "stage_open_failed",
            "texture_refs": [],
            "missing_textures": [],
            "unresolved_dependencies": [],
            "size_m": None,
            "bbox_min_m": None,
            "bbox_max_m": None,
            "up_axis": None,
            "meters_per_unit": None,
        }
    up_axis = UsdGeom.GetStageUpAxis(stage)
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    tex_refs: list[str] = []
    missing: list[str] = []

    for prim in stage.Traverse():
        is_tex_shader = False
        if prim.GetTypeName() == "Shader":
            sid = str(UsdShade.Shader(prim).GetIdAttr().Get() or "")
            if sid in ("UsdUVTexture", "OmniPBR", "OmniGlass") or "Texture" in sid:
                is_tex_shader = True
        for attr in prim.GetAttributes():
            val = attr.Get()
            raw_paths: list[str] = []
            if isinstance(val, Sdf.AssetPath) and val.path:
                raw_paths.append(val.path)
            elif isinstance(val, list | tuple):
                raw_paths.extend(v.path for v in val if isinstance(v, Sdf.AssetPath) and v.path)
            for raw_ref in raw_paths:
                ext = posixpath.splitext(raw_ref)[1].lower()
                if not (is_tex_shader or attr.GetName() == "inputs:file" or ext in TEXTURE_SUFFIXES):
                    continue
                try:
                    norm = normalize_texture_relpath(raw_ref)
                except ValueError:
                    continue
                tex_refs.append(norm)
                if not (usd_path.parent / norm).is_file():
                    missing.append(norm)

    _layers, _assets, raw_unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd_path)))
    parent_prefix = str(usd_path.parent) + "/"
    unresolved: list[str] = []
    for item in raw_unresolved:
        s = str(item)
        unresolved.append(s[len(parent_prefix) :] if s.startswith(parent_prefix) else s)

    dp = stage.GetDefaultPrim()
    root_prim = dp if (dp and dp.IsValid()) else stage.GetPseudoRoot()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(root_prim).ComputeAlignedRange()
    if rng.IsEmpty():
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
        )
        rng = cache.ComputeWorldBound(root_prim).ComputeAlignedRange()
    size_m = None
    bbox_min_m = None
    bbox_max_m = None
    if not rng.IsEmpty():
        lo, hi = rng.GetMin(), rng.GetMax()
        bbox_min_m = [round(float(lo[i]) * mpu, 5) for i in range(3)]
        bbox_max_m = [round(float(hi[i]) * mpu, 5) for i in range(3)]
        size_m = [round(float(hi[i] - lo[i]) * mpu, 5) for i in range(3)]

    return {
        "ok": True,
        "error": None,
        "texture_refs": sorted(set(tex_refs)),
        "missing_textures": sorted(set(missing)),
        "unresolved_dependencies": sorted(set(unresolved)),
        "size_m": size_m,
        "bbox_min_m": bbox_min_m,
        "bbox_max_m": bbox_max_m,
        "up_axis": up_axis,
        "meters_per_unit": mpu,
    }


def resolve_source_info(
    meta: dict | None,
    *,
    audit_hint: dict | None = None,
    manifest_by_sha: dict[str, dict] | None = None,
    usdc_sha256: str = "",
) -> dict:
    src = (meta or {}).get("source") if isinstance(meta, dict) else None
    src = src if isinstance(src, dict) else {}
    hint = audit_hint if isinstance(audit_hint, dict) else {}
    dataset = str(src.get("dataset") or hint.get("hf_dataset") or HF_DATASET).strip() or HF_DATASET
    revision = str(src.get("revision") or hint.get("hf_revision") or DEFAULT_REVISION).strip() or DEFAULT_REVISION
    object_path = str(src.get("object") or hint.get("hf_path") or "").strip().strip("/")
    object_id = str(src.get("object_id") or hint.get("hf_object_id") or "").strip()
    if not object_path and manifest_by_sha and usdc_sha256:
        row = manifest_by_sha.get(usdc_sha256.lower())
        if row:
            object_path = str(row.get("path") or "").strip().strip("/")
            object_id = object_id or str(row.get("object_id") or "").strip()
    return {
        "dataset": dataset,
        "revision": revision,
        "object_path": object_path,
        "object_id": object_id,
    }


def fetch_missing_textures(
    obj_dir: Path,
    missing_textures: list[str],
    source: dict,
    *,
    local_source_root: Path | None = None,
    endpoint: str | None = None,
    dry_run: bool = False,
    http_get_fn=http_get,
) -> dict:
    """Fetch missing textures into `obj_dir/<rel_path>` from `--local-source` or HF."""
    obj_dir = Path(obj_dir)
    fetched: list[dict] = []
    skipped: list[str] = []
    failed: list[dict] = []

    object_path = str(source.get("object_path") or "").strip().strip("/")
    dataset = str(source.get("dataset") or HF_DATASET).strip() or HF_DATASET
    revision = str(source.get("revision") or DEFAULT_REVISION).strip() or DEFAULT_REVISION
    base_url = f"{hf_endpoint(endpoint)}/datasets/{dataset}/resolve/{revision}"

    for raw_rel in sorted(set(missing_textures)):
        try:
            rel_tex = normalize_texture_relpath(raw_rel)
        except ValueError as exc:
            failed.append({"rel_path": raw_rel, "error": str(exc)})
            continue
        dest = obj_dir / rel_tex
        if dest.is_file() and dest.stat().st_size > 0:
            skipped.append(rel_tex)
            continue

        # 1. Try local source mirror first (supports both `<obj>/physx/<rel>` and `<obj>/<rel>`)
        data: bytes | None = None
        origin = ""
        if local_source_root is not None and object_path:
            local_root = Path(local_source_root)
            for cand in (local_root / object_path / "physx" / rel_tex, local_root / object_path / rel_tex):
                if cand.is_file() and cand.stat().st_size > 0:
                    data = cand.read_bytes()
                    origin = f"local:{cand}"
                    break

        # 2. Fall back to HF / mirror download
        if data is None:
            if not object_path:
                failed.append({"rel_path": rel_tex, "error": "missing source.object path in metadata"})
                continue
            # Upstream stores textures at `<object_path>/physx/<rel_tex>` (e.g. `.../physx/textures/foo.png`)
            url = f"{base_url}/{urllib.parse.quote(object_path)}/physx/{urllib.parse.quote(rel_tex)}"
            if dry_run:
                fetched.append({"rel_path": rel_tex, "origin": url, "dry_run": True})
                continue
            try:
                data = http_get_fn(url)
                origin = url
            except Exception as exc:
                failed.append({"rel_path": rel_tex, "origin": url, "error": str(exc)})
                continue

        if not data:
            failed.append({"rel_path": rel_tex, "origin": origin, "error": "empty texture payload"})
            continue
        if not dry_run:
            atomic_write_bytes(dest, data)
        fetched.append(
            {
                "rel_path": rel_tex,
                "origin": origin,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "dry_run": dry_run,
            }
        )

    return {"fetched": fetched, "skipped": skipped, "failed": failed}


def verify_zero_unresolved(usd_path: Path, *, inspect_fn=inspect_usd_file) -> tuple[bool, list[str], dict]:
    info = inspect_fn(usd_path)
    if not info.get("ok"):
        return False, [str(info.get("error") or "inspect_failed")], info
    leftover = sorted(set(info.get("missing_textures") or []) | set(info.get("unresolved_dependencies") or []))
    return len(leftover) == 0, leftover, info


def build_updated_metadata(
    meta: dict,
    *,
    size_m: list[float] | None,
    texture_refs: list[str],
    missing_textures: list[str],
    unresolved_dependencies: list[str],
    bbox_min_m: list[float] | None = None,
    bbox_max_m: list[float] | None = None,
    mark_runtime_ready: bool = False,
    runtime_validated: bool | None = None,
) -> dict:
    """Compute updated `metadata.json` dict with real 3D `size`, texture audit, and accurate `runtime_ready`."""
    updated = json.loads(json.dumps(meta or {}))
    valid_bbox = is_valid_size(size_m)
    if valid_bbox:
        rounded = [round(float(v), 5) for v in size_m]
        physics = dict(updated.get("physics") or {})
        physics["size"] = rounded
        updated["physics"] = physics
        geometry = dict(updated.get("geometry") or {})
        aligned = dict(geometry.get("aligned_bbox") or {})
        aligned["extents"] = rounded
        if isinstance(bbox_min_m, list | tuple) and len(bbox_min_m) == 3:
            aligned["min"] = [round(float(v), 5) for v in bbox_min_m]
        if isinstance(bbox_max_m, list | tuple) and len(bbox_max_m) == 3:
            aligned["max"] = [round(float(v), 5) for v in bbox_max_m]
        geometry["aligned_bbox"] = aligned
        updated["geometry"] = geometry

    clean_refs = sorted(set(texture_refs))
    clean_missing = sorted(set(missing_textures))
    clean_unresolved = sorted(set(unresolved_dependencies))
    assets_complete = valid_bbox and not clean_missing and not clean_unresolved

    updated["texture_refs"] = clean_refs
    updated["missing_textures"] = clean_missing
    updated["texture_audit"] = {
        "referenced": len(clean_refs),
        "missing": len(clean_missing),
        "unresolved": len(clean_unresolved),
        "zero_unresolved": not clean_missing and not clean_unresolved,
    }
    updated["assets_complete"] = assets_complete

    src = updated.get("source")
    if isinstance(src, dict) and runtime_validated is not None:
        src = dict(src)
        src["runtime_validated"] = bool(runtime_validated)
        updated["source"] = src

    effective_validated = (
        bool(runtime_validated)
        if runtime_validated is not None
        else bool((updated.get("source") or {}).get("runtime_validated"))
    )
    if not assets_complete:
        updated["runtime_ready"] = False
    elif mark_runtime_ready and effective_validated:
        updated["runtime_ready"] = True
    else:
        # Never promote to runtime_ready=True without explicit physics/runtime validation
        updated["runtime_ready"] = bool(updated.get("runtime_ready")) and effective_validated
    return updated


def find_usd_file(obj_dir: Path) -> Path | None:
    for name in ("object.usdc", "object.usd", "object.usda", "object.usdz"):
        cand = obj_dir / name
        if cand.is_file():
            return cand
    return None


def repair_object(
    obj_dir: Path,
    *,
    object_id: str | None = None,
    audit_hint: dict | None = None,
    use_audit_hint: bool = False,
    manifest_by_sha: dict[str, dict] | None = None,
    local_source_root: Path | None = None,
    endpoint: str | None = None,
    skip_textures: bool = False,
    skip_metadata: bool = False,
    mark_runtime_ready: bool = False,
    runtime_validated: bool | None = None,
    dry_run: bool = False,
    inspect_fn=inspect_usd_file,
    http_get_fn=http_get,
) -> dict:
    """Audit, restore missing textures, verify zero unresolved deps, and update `metadata.json` for one object."""
    obj_dir = Path(obj_dir)
    oid = object_id or "/".join(obj_dir.parts[-3:])
    meta_path = obj_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    usd_path = find_usd_file(obj_dir)

    if use_audit_hint and audit_hint:
        before = {"ok": False, "error": "prefer_audit_hint"}
    else:
        before = inspect_fn(usd_path) if usd_path is not None else {"ok": False, "error": "missing_usd_file"}
    # If pxr is unavailable locally on binary .usdc (or use_audit_hint requested), fall back to precomputed audit_hint
    if not before.get("ok") and audit_hint:
        tex_refs = list(audit_hint.get("texture_refs") or [])
        missing_before = []
        for r in tex_refs:
            norm = normalize_texture_relpath(r)
            cand = obj_dir / norm
            if not (cand.is_file() and cand.stat().st_size > 0):
                missing_before.append(norm)
        before = {
            "ok": True,
            "error": None,
            "from_audit_hint": True,
            "texture_refs": sorted(set(tex_refs)),
            "missing_textures": sorted(set(missing_before)),
            "unresolved_dependencies": sorted(set(missing_before)),
            "size_m": audit_hint.get("size_m"),
            "bbox_min_m": audit_hint.get("bbox_min_m"),
            "bbox_max_m": audit_hint.get("bbox_max_m"),
        }

    usdc_sha = sha256_file(usd_path) if (manifest_by_sha and usd_path is not None and usd_path.is_file()) else ""
    source = resolve_source_info(meta, audit_hint=audit_hint, manifest_by_sha=manifest_by_sha, usdc_sha256=usdc_sha)

    fetch_res = {"fetched": [], "skipped": [], "failed": []}
    if not skip_textures and before.get("missing_textures"):
        fetch_res = fetch_missing_textures(
            obj_dir,
            list(before["missing_textures"]),
            source,
            local_source_root=local_source_root,
            endpoint=endpoint,
            dry_run=dry_run,
            http_get_fn=http_get_fn,
        )

    # Post-repair verification
    if dry_run:
        remaining_missing = sorted(
            set(before.get("missing_textures") or [])
            - {f["rel_path"] for f in fetch_res["fetched"]}
            - set(fetch_res["skipped"])
        )
        zero_unresolved = len(remaining_missing) == 0 and not fetch_res["failed"]
        after = {
            **before,
            "missing_textures": remaining_missing,
            "unresolved_dependencies": remaining_missing,
        }
    elif before.get("from_audit_hint"):
        tex_refs = list(before.get("texture_refs") or [])
        remaining_missing = sorted(
            normalize_texture_relpath(r)
            for r in tex_refs
            if not (
                (obj_dir / normalize_texture_relpath(r)).is_file()
                and (obj_dir / normalize_texture_relpath(r)).stat().st_size > 0
            )
        )
        zero_unresolved = len(remaining_missing) == 0
        after = {
            **before,
            "missing_textures": remaining_missing,
            "unresolved_dependencies": remaining_missing,
        }
    elif usd_path is not None:
        zero_unresolved, _leftover, after = verify_zero_unresolved(usd_path, inspect_fn=inspect_fn)
    else:
        zero_unresolved, after = False, before

    size_m = after.get("size_m") or (audit_hint or {}).get("size_m")
    bbox_min_m = after.get("bbox_min_m") or (audit_hint or {}).get("bbox_min_m")
    bbox_max_m = after.get("bbox_max_m") or (audit_hint or {}).get("bbox_max_m")

    updated_meta = build_updated_metadata(
        meta,
        size_m=size_m,
        texture_refs=list(after.get("texture_refs") or []),
        missing_textures=list(after.get("missing_textures") or []),
        unresolved_dependencies=list(after.get("unresolved_dependencies") or []),
        bbox_min_m=bbox_min_m,
        bbox_max_m=bbox_max_m,
        mark_runtime_ready=mark_runtime_ready,
        runtime_validated=runtime_validated,
    )
    metadata_written = False
    if not skip_metadata and meta_path.parent.is_dir():
        if not dry_run:
            atomic_write_json(meta_path, updated_meta)
        metadata_written = True

    return {
        "id": oid,
        "dir": str(obj_dir),
        "ok": bool(after.get("ok")),
        "error": after.get("error"),
        "size_m": size_m,
        "missing_before": list(before.get("missing_textures") or []),
        "missing_after": list(after.get("missing_textures") or []),
        "unresolved_after": list(after.get("unresolved_dependencies") or []),
        "zero_unresolved": zero_unresolved,
        "fetched_count": len(fetch_res["fetched"]),
        "fetched_bytes": sum(int(f.get("bytes") or 0) for f in fetch_res["fetched"]),
        "skipped_count": len(fetch_res["skipped"]),
        "failed_fetches": fetch_res["failed"],
        "assets_complete": updated_meta["assets_complete"],
        "runtime_ready": updated_meta["runtime_ready"],
        "metadata_written": metadata_written,
        "dry_run": dry_run,
    }


def discover_usdcraft_deformables(root: Path, *, only_ids: set[str] | None = None) -> list[tuple[str, Path]]:
    """Find `Deformable/usdcraft_daily_*/*` directories under `root` (or `root/Object/RoboDojo`)."""
    root = Path(root)
    base = root / "Object" / "RoboDojo" if (root / "Object" / "RoboDojo").is_dir() else root
    deform_dir = base / "Deformable"
    if not deform_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for cat_dir in sorted(deform_dir.glob("usdcraft_daily_*")):
        if not cat_dir.is_dir():
            continue
        for inst_dir in sorted(cat_dir.iterdir()):
            if not inst_dir.is_dir():
                continue
            oid = f"Deformable/{cat_dir.name}/{inst_dir.name}"
            if only_ids is not None and oid not in only_ids:
                continue
            found.append((oid, inst_dir))
    return found


def repair_batch(
    root: Path,
    *,
    only_ids: set[str] | None = None,
    audit_json: Path | None = None,
    use_audit_hint: bool = False,
    manifest_csv: Path | None = None,
    local_source_root: Path | None = None,
    endpoint: str | None = None,
    workers: int = 8,
    progress_every: int = 0,
    skip_textures: bool = False,
    skip_metadata: bool = False,
    mark_runtime_ready: bool = False,
    runtime_validated: bool | None = None,
    dry_run: bool = False,
    inspect_fn=inspect_usd_file,
    http_get_fn=http_get,
) -> dict:
    t0 = time.monotonic()
    hints_by_id: dict[str, dict] = {}
    if audit_json is not None and Path(audit_json).is_file():
        audit_doc = json.loads(Path(audit_json).read_text(encoding="utf-8"))
        for rec in audit_doc.get("objects") or []:
            if isinstance(rec, dict) and rec.get("id"):
                hints_by_id[rec["id"]] = rec

    manifest_by_sha = (
        load_hf_manifest_by_sha(manifest_csv=manifest_csv, endpoint=endpoint, http_get_fn=http_get_fn)
        if manifest_csv is not None
        else None
    )
    targets = discover_usdcraft_deformables(root, only_ids=only_ids)
    results: list[dict] = []

    def _run(pair: tuple[str, Path]) -> dict:
        oid, obj_dir = pair
        return repair_object(
            obj_dir,
            object_id=oid,
            audit_hint=hints_by_id.get(oid),
            use_audit_hint=use_audit_hint,
            manifest_by_sha=manifest_by_sha,
            local_source_root=local_source_root,
            endpoint=endpoint,
            skip_textures=skip_textures,
            skip_metadata=skip_metadata,
            mark_runtime_ready=mark_runtime_ready,
            runtime_validated=runtime_validated,
            dry_run=dry_run,
            inspect_fn=inspect_fn,
            http_get_fn=http_get_fn,
        )

    done_fetched = 0
    done_bytes = 0
    done_failed = 0
    total_n = len(targets)

    def _log_progress(idx: int) -> None:
        if progress_every > 0 and (idx % progress_every == 0 or idx == total_n):
            elapsed = max(time.monotonic() - t0, 1e-6)
            print(
                f"[repair] {idx}/{total_n} ({100.0 * idx / max(total_n, 1):.1f}%) "
                f"fetched={done_fetched} ({done_bytes / 1e6:.1f} MB) failed={done_failed} "
                f"elapsed={elapsed:.1f}s ({idx / elapsed:.1f} obj/s)",
                file=sys.stderr,
                flush=True,
            )

    max_workers = max(1, int(workers))
    if max_workers == 1 or total_n <= 1:
        for idx, pair in enumerate(targets, 1):
            r = _run(pair)
            results.append(r)
            done_fetched += int(r["fetched_count"])
            done_bytes += int(r["fetched_bytes"])
            done_failed += len(r["failed_fetches"])
            _log_progress(idx)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run, pair) for pair in targets]
            for idx, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                done_fetched += int(r["fetched_count"])
                done_bytes += int(r["fetched_bytes"])
                done_failed += len(r["failed_fetches"])
                _log_progress(idx)
        results.sort(key=lambda r: r["id"])

    elapsed_s = round(time.monotonic() - t0, 2)
    summary = {
        "total": len(results),
        "ok": sum(1 for r in results if r["ok"]),
        "zero_unresolved": sum(1 for r in results if r["zero_unresolved"]),
        "still_missing_textures": sum(1 for r in results if r["missing_after"]),
        "valid_size": sum(1 for r in results if is_valid_size(r["size_m"])),
        "assets_complete": sum(1 for r in results if r["assets_complete"]),
        "runtime_ready": sum(1 for r in results if r["runtime_ready"]),
        "textures_fetched": sum(int(r["fetched_count"]) for r in results),
        "textures_skipped": sum(int(r["skipped_count"]) for r in results),
        "bytes_fetched": sum(int(r["fetched_bytes"]) for r in results),
        "fetch_failures": sum(len(r["failed_fetches"]) for r in results),
        "elapsed_s": elapsed_s,
        "dry_run": dry_run,
    }
    return {"summary": summary, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Assets root or Object/RoboDojo root")
    parser.add_argument(
        "--objects", nargs="*", help="Optional object IDs to repair (e.g. Deformable/usdcraft_daily_abaya/00001)"
    )
    parser.add_argument("--audit-json", type=Path, help="Optional precomputed deformable_audit.json")
    parser.add_argument(
        "--use-audit-hint",
        action="store_true",
        help="Prefer precomputed audit-json hints over per-object pxr open during download",
    )
    parser.add_argument("--manifest-csv", type=Path, help="Optional local USDCraft-Daily-10K manifest.csv")
    parser.add_argument("--local-source", type=Path, help="Optional local mirror of USDCraft-Daily-10K packages")
    parser.add_argument(
        "--hf-endpoint", default=None, help="Hugging Face endpoint (default HF_ENDPOINT or huggingface.co)"
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent repair workers (default 8)")
    parser.add_argument(
        "--progress-every", type=int, default=100, help="Log progress to stderr every N objects (0=off)"
    )
    parser.add_argument("--skip-textures", action="store_true", help="Only update metadata without fetching textures")
    parser.add_argument(
        "--skip-metadata", action="store_true", help="Only fetch/verify textures without editing metadata.json"
    )
    parser.add_argument(
        "--mark-runtime-ready",
        action="store_true",
        help="Allow runtime_ready=true when assets_complete & runtime_validated",
    )
    parser.add_argument("--runtime-validated", action="store_true", help="Stamp source.runtime_validated=true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Inspect and report planned repairs without writing files"
    )
    parser.add_argument("--report", type=Path, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    only_ids = set(args.objects) if args.objects else None
    report = repair_batch(
        args.root,
        only_ids=only_ids,
        audit_json=args.audit_json,
        use_audit_hint=args.use_audit_hint,
        manifest_csv=args.manifest_csv,
        local_source_root=args.local_source,
        endpoint=args.hf_endpoint,
        workers=args.workers,
        progress_every=args.progress_every,
        skip_textures=args.skip_textures,
        skip_metadata=args.skip_metadata,
        mark_runtime_ready=args.mark_runtime_ready,
        runtime_validated=True if args.runtime_validated else None,
        dry_run=args.dry_run,
    )
    if args.report:
        atomic_write_json(args.report, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if report["summary"]["fetch_failures"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
