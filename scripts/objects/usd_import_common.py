"""Shared Hugging Face download, mass clamping, USD reparenting/texture, and validation helpers.

Extracted from ``scripts/objects/palatial.py`` and ``scripts/objects/usdcraft.py`` so both importers
share a single tested implementation while keeping their public APIs and CLI behavior identical.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

try:
    from scripts.objects import articulated
except ImportError:  # direct script execution from scripts/objects/
    import articulated  # type: ignore[no-redef]

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
USER_AGENT = "curl/8.0"
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
MIN_LINK_MASS_KG = 0.02
DEFAULT_MIN_ARTICULATED_MASS_KG = 0.05

APP = None


def hf_endpoint(endpoint: str | None = None, *, default: str = DEFAULT_HF_ENDPOINT) -> str:
    raw = endpoint or os.environ.get("HF_ENDPOINT") or default
    return raw.rstrip("/")


def pxr_modules(app_sink: dict[str, Any] | None = None, *, include_vt: bool = False):
    """Import pxr modules lazily, falling back to headless Isaac SimulationApp when standalone usd-core is absent."""
    try:
        from pxr import Usd  # noqa: F401
    except ImportError:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
        globals()["APP"] = app
        if app_sink is not None:
            app_sink["APP"] = app
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

    if include_vt:
        from pxr import Vt

        return Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt
    return Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils


def r4(values) -> list[float]:
    """Round iterable of floats to 4 decimal places without negative zero."""
    return [round(float(value), 4) + 0.0 for value in values]


def usdz_zip_writer(Sdf, Usd):
    """Return ``Sdf.ZipFileWriter`` (usd-core 25.x+) or ``Usd.ZipFileWriter`` (older Isaac Sim) lazily."""
    return getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter


def pack_usdz(package: Path, entries: list[tuple[Path | str, str]], *, Sdf=None, Usd=None) -> Path:
    """Create a USDZ archive at ``package`` from ``(src_path, archive_name)`` pairs with Discard on failure."""
    if Sdf is None or Usd is None:
        from pxr import Sdf as _Sdf, Usd as _Usd

        Sdf = _Sdf if Sdf is None else Sdf
        Usd = _Usd if Usd is None else Usd
    package = Path(package)
    package.unlink(missing_ok=True)
    archive = usdz_zip_writer(Sdf, Usd).CreateNew(str(package))
    try:
        for src_path, archive_name in entries:
            if not archive.AddFile(str(src_path), archive_name):
                raise ValueError(f"USDZ packaging failed for {archive_name}")
        archive.Save()
    except Exception:
        archive.Discard()
        raise
    return package


def box_placement_metadata(size, *, round_4: bool = False) -> tuple[dict, dict]:
    """Conservative box geometry and bottom placement frame for rigid objects."""
    fmt = r4 if round_4 else (lambda vals: [float(v) for v in vals])
    sx, sy, sz = (float(size[0]), float(size[1]), float(size[2]))
    corners = [[x, y, z] for x in (-sx / 2, sx / 2) for y in (-sy / 2, sy / 2) for z in (-sz / 2, sz / 2)]
    radius = math.hypot(sx, sy) / 2
    box = {"extents": fmt([sx, sy, sz]), "vertices": [fmt(corner) for corner in corners]}
    radius_out = round(radius, 4) + 0.0 if round_4 else radius
    z_bottom = round(-sz / 2, 4) + 0.0 if round_4 else -sz / 2
    return {"aligned_bbox": box, "oriented_bbox": box, "radius": radius_out}, {
        "place": {
            "up": {
                "orientation": [1, 0, 0, 0],
                "projection_circle": {"center": [0, 0, z_bottom, 1, 0, 0, 0], "radius": radius_out},
            }
        }
    }


def scan_robodojo_metadata(assets_dir: Path, *, ignore_errors: bool = False):
    """Yield ``(oid_rel, category, meta_dict)`` for every ``Object/*/*/*/*/metadata.json`` under ``assets_dir``."""
    base = Path(assets_dir)
    if not base.exists():
        return
    for meta_path in base.glob("Object/*/*/*/*/metadata.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            if ignore_errors:
                continue
            raise
        oid_rel = "/".join(meta_path.parts[-4:-1])
        category = meta_path.parts[-3]
        yield oid_rel, category, meta


def http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    attempts: int = 6,
    timeout: float = 120.0,
    backoff: float = 2.0,
    user_agent: str = USER_AGENT,
    retryable_codes: frozenset[int] | set[int] = RETRYABLE_HTTP_CODES,
    sleep_fn=time.sleep,
) -> tuple[bytes, dict[str, str]]:
    """GET ``url`` with exponential backoff on HTTP 429/5xx and transient network errors."""
    req_headers = {"User-Agent": user_agent}
    if headers:
        req_headers.update(headers)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_headers = getattr(resp, "headers", None)
                resp_headers = {k.lower(): v for k, v in raw_headers.items()} if raw_headers else {}
                return resp.read(), resp_headers
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in retryable_codes or attempt == attempts - 1:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = backoff * (2**attempt)
            if retry_after:
                try:
                    delay = max(delay, min(float(retry_after), 60.0))
                except ValueError:
                    pass
            sleep_fn(delay)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt == attempts - 1:
                raise
            sleep_fn(backoff * (2**attempt))
    assert last_exc is not None
    raise last_exc


def list_hf_tree(
    repo: str,
    subpath: str = "",
    *,
    revision: str = "main",
    endpoint: str | None = None,
    attempts: int = 6,
    quote_safe: str = "/",
    get_fn: Callable[..., tuple[bytes, dict[str, str]]] = http_get,
) -> list[tuple[str, int]]:
    """List ``(path, size)`` file entries under ``subpath`` from the Hugging Face tree API with pagination."""
    base = hf_endpoint(endpoint)
    quoted = f"/{urllib.parse.quote(subpath.strip('/'), safe=quote_safe)}" if subpath.strip("/") else ""
    url: str | None = f"{base}/api/datasets/{repo}/tree/{revision}{quoted}?recursive=true&expand=false"
    out: list[tuple[str, int]] = []
    while url:
        body, headers = get_fn(url, attempts=attempts)
        for entry in json.loads(body.decode("utf-8")):
            if entry.get("type") == "file":
                out.append((entry["path"], int(entry.get("size") or 0)))
        link = headers.get("link", "")
        nxt = [part for part in link.split(",") if 'rel="next"' in part]
        if nxt:
            raw_next = nxt[0].split(";")[0].strip(" <>")
            url = urllib.parse.urljoin(base + "/", raw_next)
        else:
            url = None
    return out


def decompress_zst(data: bytes) -> bytes:
    """Decompress a ``.zst`` payload using ``zstandard`` if available, else the ``zstd`` CLI."""
    try:
        import zstandard

        return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
    except ImportError:
        pass
    proc = subprocess.run(["zstd", "-dc"], input=data, capture_output=True, check=True)
    return proc.stdout


def read_shard_slice(
    sources_dir: Path,
    arrow_entry: dict,
    resolve_url_fn: Callable[[str], str],
    *,
    get_fn: Callable[..., tuple[bytes, dict[str, str]]] = http_get,
) -> bytes:
    """Read a ``.tar.zst`` slice from local ``shards/NNNNN.tar`` if present, else via HTTP Range GET."""
    shard_id = int(arrow_entry.get("shard_id", 0))
    offset = int(arrow_entry["offset"])
    size = int(arrow_entry["size"])
    if offset < 0 or size <= 0:
        raise ValueError(f"invalid byte range for {arrow_entry.get('path')}: offset={offset}, size={size}")

    local_shard = Path(sources_dir) / "shards" / f"{shard_id:05d}.tar"
    if local_shard.is_file() and local_shard.stat().st_size >= offset + size:
        with local_shard.open("rb") as fh:
            fh.seek(offset)
            return fh.read(size)

    shard_rel = f"shards/{shard_id:05d}.tar"
    url = resolve_url_fn(shard_rel)
    data, _ = get_fn(url, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
    if len(data) != size:
        # Some mirrors ignore Range and return the entire shard; slice defensively if so.
        if len(data) >= offset + size:
            return data[offset : offset + size]
        raise ValueError(f"short Range response for {arrow_entry.get('path')}: got {len(data)} bytes, expected {size}")
    return data


def bbox_vertices(extents: list[float]) -> list[list[float]]:
    """Return the 8 axis-aligned corner vertices centered at the origin for ``extents = [sx, sy, sz]``."""
    hx, hy, hz = [e / 2.0 for e in extents]
    return [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]


def rewrite_layer_paths(
    layer,
    remap_pairs: list[tuple],
    *,
    Sdf_mod=None,
    pxr_fn: Callable[[], tuple[Any, ...]] = pxr_modules,
) -> tuple[int, int]:
    """Explicitly rewrite ``RelationshipSpec.targetPathList`` and ``AttributeSpec.connectionPathList`` across ``layer``.

    Required for USD 24.x (Isaac Sim 5.1) where ``Sdf.Layer.Apply(BatchNamespaceEdit)`` does not reliably retarget
    relationship target lists or shader attribute connection lists after reparenting/renaming prims.
    Returns ``(rels_rewritten, conns_rewritten)``.
    """
    if Sdf_mod is None:
        _, Sdf_mod, _, _, _, _, _ = pxr_fn()

    ordered = sorted(remap_pairs, key=lambda pair: len(str(pair[0])), reverse=True)

    def _remap(p):
        for src_p, dst_p in ordered:
            if p == src_p or p.HasPrefix(src_p):
                return p.ReplacePrefix(src_p, dst_p)
        return p

    rels_n = 0
    conns_n = 0

    def _visit(prim_spec):
        nonlocal rels_n, conns_n
        for prop in prim_spec.properties:
            if isinstance(prop, Sdf_mod.RelationshipSpec):
                targets = list(prop.targetPathList.GetAddedOrExplicitItems())
                if targets:
                    updated = [_remap(t) for t in targets]
                    if updated != targets:
                        prop.targetPathList.ClearEdits()
                        prop.targetPathList.explicitItems = updated
                        rels_n += 1
            elif isinstance(prop, Sdf_mod.AttributeSpec):
                conns = list(prop.connectionPathList.GetAddedOrExplicitItems())
                if conns:
                    updated = [_remap(c) for c in conns]
                    if updated != conns:
                        prop.connectionPathList.ClearEdits()
                        prop.connectionPathList.explicitItems = updated
                        conns_n += 1
        for child in prim_spec.nameChildren:
            _visit(child)

    for top in layer.rootPrims:
        _visit(top)
    return rels_n, conns_n


def rename_root_and_rewrite_paths(
    flat,
    src_root: str,
    *,
    pxr_fn: Callable[[], tuple[Any, ...]] = pxr_modules,
) -> None:
    """Rename ``src_root`` (e.g. ``/Asset``) to ``/root`` and rewrite all internal relationship/connection targets."""
    _, Sdf, _, _, _, _, _ = pxr_fn()
    root_path = Sdf.Path(src_root)
    dst_root = Sdf.Path("/root")
    if root_path == dst_root:
        flat.defaultPrim = "root"
        return

    rename = Sdf.BatchNamespaceEdit()
    rename.Add(root_path, dst_root)
    if not flat.CanApply(rename):
        raise ValueError(f"cannot rename {src_root} -> /root")
    flat.Apply(rename)
    rewrite_layer_paths(flat, [(root_path, dst_root)], Sdf_mod=Sdf)
    flat.defaultPrim = "root"


def parse_int(value: object, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def fetch_packages(
    entries: list[dict],
    out_dir: Path,
    *,
    fetch_one: Callable[..., dict],
    repo: str,
    canonical_url_str: str,
    license_str: str,
    attribution: str,
    error_id_keys: tuple[str, str] = ("id", "path"),
    revision: str = "main",
    endpoint: str | None = None,
    workers: int = 4,
    attempts: int = 6,
) -> dict:
    """Download selected packages into ``out_dir`` (sequential or threaded) and write ``UPSTREAM.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok: list[dict] = []
    failed: list[dict] = []

    def _err_row(entry: dict, exc: Exception) -> dict:
        return {
            **{k: entry.get(k, "") for k in error_id_keys},
            "error": f"{type(exc).__name__}: {exc}",
        }

    if workers <= 1 or len(entries) <= 1:
        for entry in entries:
            try:
                ok.append(fetch_one(entry, out_dir, revision=revision, endpoint=endpoint, attempts=attempts))
            except Exception as exc:
                failed.append(_err_row(entry, exc))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(fetch_one, entry, out_dir, revision=revision, endpoint=endpoint, attempts=attempts): entry
                for entry in entries
            }
            for fut in as_completed(futs):
                entry = futs[fut]
                try:
                    ok.append(fut.result())
                except Exception as exc:
                    failed.append(_err_row(entry, exc))

    upstream = {
        "dataset": repo,
        "url": canonical_url_str,
        "endpoint": hf_endpoint(endpoint),
        "revision": revision,
        "license": license_str,
        "attribution": attribution,
        "packages_fetched": len(ok),
        "packages_failed": len(failed),
    }
    atomic_write_bytes(
        out_dir / "UPSTREAM.json",
        (json.dumps(upstream, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    return {"fetched": ok, "failed": failed}


def resolve_collision_free_name(name: str, used: set[str], *, prefix: str = "") -> str:
    """Pick a collision-free prim name under ``/root`` when reparenting links."""
    if name not in used:
        return name
    base = f"{prefix}{name}"
    if prefix and base not in used:
        return base
    idx = 1
    while f"{base}_{idx}" in used:
        idx += 1
    return f"{base}_{idx}"


def scale_with_floor(raw: dict[str, float], target: float, floor: float) -> dict[str, float]:
    """Scale positive weights in ``raw`` to sum to ``target`` while keeping every entry >= ``floor``."""
    n = len(raw)
    if n == 0:
        return {}
    if target <= floor * n + 1e-12:
        return {k: floor for k in raw}
    total_raw = sum(raw.values())
    if total_raw <= 0:
        return {k: target / n for k in raw}
    vals = {k: v * (target / total_raw) for k, v in raw.items()}
    pinned: set[str] = set()
    while True:
        newly_pinned = [k for k, v in vals.items() if k not in pinned and v < floor]
        if not newly_pinned:
            break
        for k in newly_pinned:
            vals[k] = floor
            pinned.add(k)
        remaining_keys = [k for k in raw if k not in pinned]
        if not remaining_keys:
            break
        rem_target = target - floor * len(pinned)
        rem_raw = sum(raw[k] for k in remaining_keys)
        if rem_target <= 0 or rem_raw <= 0:
            for k in remaining_keys:
                vals[k] = floor
            break
        for k in remaining_keys:
            vals[k] = raw[k] * (rem_target / rem_raw)
    return vals


def clamp_link_masses(
    links: list[str],
    authored_masses: dict[str, float],
    volumes: dict[str, float],
    *,
    max_total_mass: float,
    min_total_mass: float = DEFAULT_MIN_ARTICULATED_MASS_KG,
    min_link_mass: float = MIN_LINK_MASS_KG,
    free_mass_mode: str = "volume",
    filled_key: str = "filled",
    include_min_link: bool = True,
) -> tuple[dict[str, float], dict]:
    """Compute final per-link masses, clamping tiny links >= ``min_link_mass`` and total within bounds."""
    if not links:
        raise ValueError("no links to assign mass to")
    if max_total_mass <= 0 or min_total_mass <= 0 or min_total_mass > max_total_mass:
        raise ValueError(f"invalid mass bounds: [{min_total_mass}, {max_total_mass}]")

    eff_min_link = min(min_link_mass, max_total_mass / len(links))
    valid_authored = {
        p: float(m) for p, m in authored_masses.items() if p in links and m is not None and math.isfinite(m) and m > 0
    }
    raw_total = sum(valid_authored.values())
    free = [p for p in links if p not in valid_authored]

    masses: dict[str, float] = {}
    clamped = False
    filled = bool(free)

    if not free:
        target_total = raw_total
        if raw_total > max_total_mass:
            target_total = max_total_mass
            clamped = True
        elif raw_total < min_total_mass:
            target_total = min_total_mass
            clamped = True

        if clamped:
            masses = scale_with_floor(valid_authored, target_total, eff_min_link)
        else:
            masses = {p: max(eff_min_link, valid_authored[p]) for p in links}
            if free_mass_mode == "volume" and any(masses[p] > valid_authored[p] + 1e-9 for p in links):
                clamped = True
            if sum(masses.values()) > max_total_mass + 1e-9:
                masses = scale_with_floor(valid_authored, max_total_mass, eff_min_link)
                clamped = True
    else:
        min_free_budget = eff_min_link * len(free)
        max_authored_budget = max(eff_min_link * len(valid_authored), max_total_mass - min_free_budget)
        floored_authored = {p: max(eff_min_link, m) for p, m in valid_authored.items()}
        if (
            free_mass_mode == "volume"
            and valid_authored
            and any(floored_authored[p] > valid_authored[p] + 1e-9 for p in valid_authored)
        ):
            clamped = True
        if valid_authored and sum(floored_authored.values()) > max_authored_budget + 1e-9:
            masses.update(scale_with_floor(valid_authored, max_authored_budget, eff_min_link))
            clamped = True
        else:
            masses.update(floored_authored)

        authored_sum = sum(masses.values())
        min_vol_floor = 0.005**3 if free_mass_mode != "volume" else 1e-9
        free_vols = {p: max(float(volumes.get(p, 0.005**3)), min_vol_floor) for p in free}
        if free_mass_mode == "volume":
            default_free_total = max(min_free_budget, sum(free_vols.values()) * 400.0)
            rem_max = max(min_free_budget, max_total_mass - authored_sum)
            rem_min = max(min_free_budget, min_total_mass - authored_sum)
            target_free = min(max(default_free_total, rem_min), rem_max)
        else:
            target_total = min(max(authored_sum + min_free_budget, min_total_mass), max_total_mass)
            target_free = max(min_free_budget, target_total - authored_sum)
        masses.update(scale_with_floor(free_vols, target_free, eff_min_link))

    final_total = sum(masses.values())
    info: dict[str, Any] = {
        "raw_authored_kg": round(raw_total, 4),
        "final_kg": round(final_total, 4),
        "clamped": clamped,
        filled_key: filled,
        "bounds_kg": (
            [round(min_total_mass, 4), round(max_total_mass, 4)]
            if not include_min_link
            else [min_total_mass, max_total_mass]
        ),
    }
    if include_min_link:
        info["min_link_kg"] = round(eff_min_link, 4)
    return masses, info


def reparent_links_to_root(
    flat,
    src_root: str,
    *,
    promote_links: bool = True,
    preserve_inherited_materials: bool = False,
    name_prefix: str = "",
    pxr_fn: Callable[[], tuple[Any, ...]] = pxr_modules,
) -> list[tuple[str, str]]:
    """Optionally promote nested ``RigidBodyAPI`` links to direct children of ``/root`` and rename ``src_root``.

    Explicitly rewrites BOTH ``RelationshipSpec.targetPathList`` (e.g. ``physics:body0``/``body1``,
    ``material:binding``) AND ``AttributeSpec.connectionPathList`` because ``Sdf.Layer.Apply(BatchNamespaceEdit)``
    in USD 24.x does not always retarget them.
    """
    Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, _ = pxr_fn()

    tmp_stage = Usd.Stage.Open(flat)
    root_path = Sdf.Path(src_root)
    root_prim = tmp_stage.GetPrimAtPath(root_path)
    if not root_prim:
        raise ValueError(f"missing root prim {src_root}")

    nested_links = (
        [
            p
            for p in Usd.PrimRange(root_prim)
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
            and p.GetPath().GetParentPath() != root_path
            and p.GetPath() != root_path
        ]
        if promote_links
        else []
    )

    anc_transforms: list[tuple[object, object]] = []
    inherited_mats: list[tuple[object, object]] = []
    for link in nested_links:
        if UsdGeom.Xformable(link) and not UsdGeom.Xformable(link).GetResetXformStack():
            anc_xf = None
            cur = link.GetParent()
            chain = []
            while cur and cur.GetPath() != root_path:
                if UsdGeom.Xformable(cur):
                    cur_xf = UsdGeom.Xformable(cur)
                    mat = cur_xf.GetLocalTransformation()
                    if mat != Gf.Matrix4d(1.0):
                        chain.append(mat)
                    if cur_xf.GetResetXformStack():
                        break
                cur = cur.GetParent()
            for mat in chain:
                anc_xf = mat if anc_xf is None else (anc_xf * mat)
            if anc_xf is not None and anc_xf != Gf.Matrix4d(1.0):
                anc_transforms.append((link, anc_xf))

        if preserve_inherited_materials:
            link_binding = UsdShade.MaterialBindingAPI(link).GetDirectBinding()
            if not link_binding.GetMaterialPath():
                cur = link.GetParent()
                while cur and cur.GetPath() != root_path:
                    anc_binding = UsdShade.MaterialBindingAPI(cur).GetDirectBinding()
                    mat_path = anc_binding.GetMaterialPath()
                    if mat_path:
                        mat_prim = tmp_stage.GetPrimAtPath(mat_path)
                        if mat_prim:
                            inherited_mats.append((link, UsdShade.Material(mat_prim)))
                        break
                    cur = cur.GetParent()

    for link, anc_xf in anc_transforms:
        xf = UsdGeom.Xformable(link)
        ops, reset = xf.GetOrderedXformOps(), xf.GetResetXformStack()
        op = xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "ofw_reparent")
        op.Set(anc_xf)
        xf.SetXformOpOrder([op, *ops], reset)

    for link, mat in inherited_mats:
        UsdShade.MaterialBindingAPI.Apply(link).Bind(mat)

    moved: list[tuple[str, str]] = []
    if nested_links:
        parent_containers = {p.GetPath().GetParentPath() for p in nested_links}
        used_names = {c.GetName() for c in root_prim.GetChildren()}
        ordered_links = sorted(nested_links, key=lambda p: len(p.GetPath().pathString), reverse=True)
        edit = Sdf.BatchNamespaceEdit()
        for link in ordered_links:
            old_path = link.GetPath()
            dest_name = resolve_collision_free_name(link.GetName(), used_names, prefix=name_prefix)
            used_names.add(dest_name)
            new_path = root_path.AppendChild(dest_name)
            edit.Add(old_path, new_path)
            moved.append((str(old_path), str(new_path)))
        if not flat.CanApply(edit):
            raise ValueError(f"cannot reparent nested links: {moved}")
        flat.Apply(edit)

        cleanup = Sdf.BatchNamespaceEdit()
        removed_any = False
        for container in sorted(parent_containers, key=lambda p: len(str(p)), reverse=True):
            spec = flat.GetPrimAtPath(container)
            if spec and not spec.nameChildren:
                cleanup.Add(container, Sdf.Path.emptyPath)
                removed_any = True
        if removed_any and flat.CanApply(cleanup):
            flat.Apply(cleanup)

    if root_path != Sdf.Path("/root"):
        rename = Sdf.BatchNamespaceEdit()
        rename.Add(root_path, Sdf.Path("/root"))
        if not flat.CanApply(rename):
            raise ValueError(f"cannot rename {root_path} to /root")
        flat.Apply(rename)

    remap_pairs: list[tuple[Sdf.Path, Sdf.Path]] = []
    for old_s, new_s in moved:
        old_p = Sdf.Path(old_s)
        new_p = Sdf.Path(new_s)
        if root_path != Sdf.Path("/root"):
            new_p = new_p.ReplacePrefix(root_path, Sdf.Path("/root"))
        remap_pairs.append((old_p, new_p))
        if root_path != Sdf.Path("/root"):
            old_under_root = old_p.ReplacePrefix(root_path, Sdf.Path("/root"))
            if old_under_root != new_p:
                remap_pairs.append((old_under_root, new_p))
    if root_path != Sdf.Path("/root"):
        remap_pairs.append((root_path, Sdf.Path("/root")))
    rewrite_layer_paths(flat, remap_pairs, Sdf_mod=Sdf)
    flat.defaultPrim = "root"
    return moved


def copy_and_rewrite_textures(
    flat,
    source_usd: Path,
    target_dir: Path,
    *,
    sanitize_spaces: bool = False,
    flatten_to_textures: bool = False,
    pxr_fn: Callable[[], tuple[Any, ...]] = pxr_modules,
) -> list[str]:
    """Copy referenced external textures into ``target_dir/textures/`` with ``./textures/...`` paths."""
    _, Sdf, _, _, _, _, _ = pxr_fn()

    src_dir = source_usd.parent.resolve()
    copied: list[str] = []
    seen_map: dict[Path, str] = {}
    used_rels: set[str] = set()

    def _rewrite_asset_path(ap):
        raw = ap.path
        resolved_str = ap.resolvedPath or ""
        if not raw and not resolved_str:
            return ap
        cand = Path(resolved_str) if resolved_str else (src_dir / raw)
        if not cand.is_file():
            alt = src_dir / raw
            if alt.is_file():
                cand = alt
            else:
                return ap
        cand = cand.resolve()
        if cand in seen_map:
            return Sdf.AssetPath(seen_map[cand])
        if flatten_to_textures:
            rel = Path("textures") / cand.name
        else:
            try:
                rel = cand.relative_to(src_dir)
            except ValueError:
                rel = Path("textures") / cand.name
            if rel.parts[0] != "textures":
                rel = Path("textures") / rel.name
        if sanitize_spaces:
            rel = Path(*(re.sub(r"\s+", "_", part) for part in rel.parts))
        stem, suffix = rel.stem, rel.suffix
        idx = 1
        while rel.as_posix() in used_rels:
            rel = rel.with_name(f"{stem}_{idx}{suffix}")
            idx += 1
        used_rels.add(rel.as_posix())
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            try:
                same = dest.samefile(cand)
            except OSError:
                same = False
            if not same:
                dest.unlink()
        if not dest.exists():
            try:
                os.link(cand, dest)
            except OSError:
                shutil.copy2(cand, dest)
        rel_str = "./" + rel.as_posix()
        seen_map[cand] = rel_str
        copied.append(rel.as_posix())
        return Sdf.AssetPath(rel_str)

    def _visit(prim_spec):
        for prop in prim_spec.properties:
            if not isinstance(prop, Sdf.AttributeSpec):
                continue
            val = prop.default
            if isinstance(val, Sdf.AssetPath):
                new_val = _rewrite_asset_path(val)
                if new_val != val:
                    prop.default = new_val
            elif isinstance(val, Sdf.AssetPathArray):
                new_arr = Sdf.AssetPathArray([_rewrite_asset_path(x) for x in val])
                if list(new_arr) != list(val):
                    prop.default = new_arr
        for child in prim_spec.nameChildren:
            _visit(child)

    for top in flat.rootPrims:
        _visit(top)
    return sorted(set(copied))


def stamp_ready(
    out_root: Path,
    object_id: str,
    check_dir: Path,
    *,
    note: str | None = None,
    checker_key: str | None = None,
    checker_fields: tuple[str, ...] = (),
) -> tuple[bool, list[str]]:
    """Record ``check_articulation.py`` / ``check_object.py`` (or custom checker) result in ``metadata.json``."""
    target = Path(out_root) / "Assets/Object/RoboDojo" / object_id
    if not (target / "metadata.json").is_file():
        target = Path(out_root) / object_id
    meta_path = target / "metadata.json"
    if not meta_path.is_file():
        return False, ["missing_metadata"]

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    parts = object_id.strip("/").split("/")
    kind, category, index = parts[-3], parts[-2], parts[-1]
    check_file = Path(check_dir) / kind / category / index / "preview" / "check.json"
    if not check_file.is_file():
        meta.setdefault("adapter", {})["validation"] = {"passed": False, "why": ["not_checked"], "note": note}
        meta["runtime_ready"] = False
        meta.setdefault("source", {})["runtime_validated"] = False
        articulated.write_json(meta_path, meta)
        return False, ["not_checked"]

    check = json.loads(check_file.read_text(encoding="utf-8"))
    if checker_key is not None:
        passed = bool(check.get("pass")) or check.get("settle") == "pass"
        why = [] if passed else list(check.get("why") or [check.get("error") or "check_failed"])
        validation = {
            checker_key: {k: check.get(k) for k in checker_fields if k in check},
            "passed": passed,
            "why": why,
            "note": note,
        }
    elif kind == "Articulation":
        passed = bool(check.get("pass"))
        if passed:
            why: list[str] = []
        else:
            why = list(articulated.failure_reasons(check))
            if check.get("checks", {}).get("rest") == "fail" and "rest" not in why:
                why = sorted(set(why + ["rest"]))
            if not why:
                why = ["unknown"]
        validation = {
            "check_articulation": {
                "pass": passed,
                "checks": check.get("checks", {}),
                "checked_at": check.get("checked_at"),
            },
            "passed": passed,
            "why": why,
            "note": note,
        }
    else:
        passed = check.get("settle") == "pass"
        why = [] if passed else ["settle"]
        validation = {
            "check_object": {
                k: check.get(k) for k in ("settle", "tilt_deg", "z_m", "expect_z_m", "checked_at") if k in check
            },
            "passed": passed,
            "why": why,
            "note": note,
        }

    meta.setdefault("adapter", {})["validation"] = validation
    meta["runtime_ready"] = passed
    meta.setdefault("source", {})["runtime_validated"] = passed
    articulated.write_json(meta_path, meta)
    return passed, why


__all__ = [
    "APP",
    "DEFAULT_HF_ENDPOINT",
    "DEFAULT_MIN_ARTICULATED_MASS_KG",
    "MIN_LINK_MASS_KG",
    "RETRYABLE_HTTP_CODES",
    "USER_AGENT",
    "atomic_write_bytes",
    "bbox_vertices",
    "box_placement_metadata",
    "clamp_link_masses",
    "copy_and_rewrite_textures",
    "decompress_zst",
    "fetch_packages",
    "hf_endpoint",
    "http_get",
    "list_hf_tree",
    "pack_usdz",
    "parse_bool",
    "parse_int",
    "pxr_modules",
    "r4",
    "read_shard_slice",
    "rename_root_and_rewrite_paths",
    "reparent_links_to_root",
    "resolve_collision_free_name",
    "rewrite_layer_paths",
    "scale_with_floor",
    "scan_robodojo_metadata",
    "sha256_file",
    "stamp_ready",
    "usdz_zip_writer",
]
