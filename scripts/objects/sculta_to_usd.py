#!/usr/bin/env python3
"""Bridge Sculta-Pipe (.sculta) B-Rep models into OpenFlywheel Real2Sim Rigid USD assets.

GPL-3.0 Boundary (binding):
    Sculta (wrong-nebula/sculta, GPL-3.0) is invoked strictly as an external CLI subprocess
    (`sculta` or `npx --no-install sculta-3d`). Never link Sculta Rust/WASM code into
    OpenFlywheel Python libraries; the exported .glb/.usdz asset data is not GPL-derived.

Pipeline:
    1. Run `sculta eval --scene --strict --critique --json --out <tmp.glb>` (plus optional preview PNG/SVG).
    2. Parse binary GLB (or glTF) directly into Z-up metres, preserving part hierarchy, linear PBR colors,
       normals, and UVs. Ensure the primary body mesh is written FIRST as `/root/visual/model`.
    3. Center the assembly at its bbox center (Z-up, metres) so `half_h = size[2] / 2` matches
       `env.scene_manager.objects.rigid.RigidObject` and `scripts/objects/check_object.py`.
    4. Synthesize PhysX GPU-compliant convex-hull colliders (`/root/collision/hull_NN`):
       - <= 64 unique vertices per hull, <= 32 vertices per face (triangulated convex hulls)
       - Flat-bottom plane tolerance enforcement (no vertex in (0, 1.5 mm) above z_min)
       - Supports `auto`, `solid`, `part_hulls`, `hollow_polar` (cups/bowls), and `hollow_rect` (baskets/trays)
       - Dense 3D cavity probe verification for hollow containers (zero hull intrusion)
    5. Author `object.usdz` (OmniPBR / OmniSurface / OmniGlass MDL + UsdPreviewSurface fallback),
       `metadata.json` (with `measurements_mm` verified against `spec.json` <= max(2 mm, 2%)),
       and `description.json` (ready for `scripts/objects/object_names.py apply`).
    6. Run `validate_rigid_asset()` round-trip verification directly on the written `object.usdz`.

Usage:
    python scripts/objects/sculta_to_usd.py \\
        scripts/objects/sculta_recipes/basket_00000.sculta \\
        --out-root /tmp/ovl/Rigid --category basket --index 0 \\
        --spec real2sim/objects/Rigid/basket/00000/spec.json \\
        --collision-mode hollow_rect

    # Apply canonical instruction names and run Isaac Sim 5.1 physics acceptance on 5090 Slurm:
    python scripts/objects/object_names.py apply /tmp/ovl
    PYTHONPATH=. python scripts/objects/check_object.py /tmp/ovl/Rigid/basket/00000 --image-dir real2sim/objects
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
from typing import Any
from urllib.parse import unquote
import uuid
import zipfile

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
except ImportError as exc:  # pragma: no cover - Isaac Sim / usd-core environments provide pxr
    raise ImportError("pxr (usd-core or Isaac Sim) is required by sculta_to_usd.py") from exc

# ---- OpenFlywheel PhysX & glTF constants ----
HULL_MAX_VERTS = 64
FACE_MAX_VERTS = 32
FLAT_BOTTOM_TOL = 0.0015  # 1.5 mm: PhysX convex cooking plane tolerance on flat bases
CAVITY_PROBE_MARGIN = 0.0004  # 0.4 mm inside inner wall surface
MIN_WALL_THICKNESS = 0.0028  # 2.8 mm recommended minimum wall thickness for rigid-bean containers
MAX_RUNTIME_MASS_KG = 0.5  # RigidObject clamps mass to <= 0.5 kg at runtime

GLB_MAGIC = 0x46546C67  # "glTF"
GLB_CHUNK_JSON = 0x4E4F534A  # "JSON"
GLB_CHUNK_BIN = 0x004E4942  # "BIN\0"
GLTF_COMPONENTS = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
GLTF_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

# glTF is Y-up (right-handed): Sculta exports (x, y, z)_Zup -> (x, z, -y)_Yup.
# Inverse back to OpenFlywheel Z-up: (x_g, y_g, z_g) -> (x_g, -z_g, y_g).
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


class ScultaError(RuntimeError):
    """Raised when the external Sculta CLI fails or reports invalid geometry."""


class ScultaCritiqueError(ScultaError):
    """Raised when --fail-on-critique is enabled and Sculta reports blocking findings."""


@dataclass
class MaterialSpec:
    name: str
    rgb: tuple[float, float, float] = (0.75, 0.75, 0.75)  # linear RGB
    alpha: float = 1.0
    roughness: float = 0.45
    metallic: float = 0.0
    transmission: float = 0.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    double_sided: bool = False
    mdl_override: str | None = None  # "OmniPBR" | "OmniSurface" | "OmniGlass"
    base_color_texture: bytes | None = None
    base_color_ext: str = "png"


@dataclass
class PartMesh:
    name: str
    points: np.ndarray  # (N, 3) float64, Z-up metres
    triangles: np.ndarray  # (F, 3) int64
    normals: np.ndarray | None  # (N, 3) float64 or None
    uv: np.ndarray | None  # (N, 2) float64 or None (USD V-up)
    material: MaterialSpec


@dataclass
class ScultaRun:
    glb_path: Path
    report: dict[str, Any]
    findings: list[dict[str, Any]]
    contacts: list[dict[str, Any]]
    elapsed_ms: float | None
    cmd: list[str]


# ---------------------------------------------------------------- Sculta CLI (external subprocess)
def resolve_sculta_cmd(sculta_bin: str | list[str] | None = None) -> list[str]:
    """Resolve external Sculta CLI command (GPL-3.0 isolated subprocess)."""
    if sculta_bin is not None:
        if isinstance(sculta_bin, list):
            return list(sculta_bin)
        return shlex.split(sculta_bin)
    env_bin = os.environ.get("OFW_SCULTA_BIN")
    if env_bin:
        return shlex.split(env_bin)
    found = shutil.which("sculta")
    if found:
        return [found]
    npx = shutil.which("npx")
    if npx:
        return [npx, "--no-install", "sculta-3d"]
    raise ScultaError(
        "Sculta CLI not found. Install native `sculta` on PATH, cache `sculta-3d` for `npx --no-install`, "
        "or pass --sculta-bin / OFW_SCULTA_BIN."
    )


def _extract_json_payload(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def run_sculta(
    script_path: Path,
    out_glb: Path,
    *,
    sculta_bin: str | list[str] | None = None,
    unit: str | None = None,
    strict: bool = True,
    critique: bool = True,
    fail_on_critique: bool = False,
    render_png: Path | None = None,
    render_view: str = "quad",
    render_size: int = 768,
    draw_svg: Path | None = None,
    timeout_s: float = 120.0,
) -> ScultaRun:
    """Invoke external Sculta CLI to compile a `.sculta` script into `.glb`."""
    script_path = Path(script_path)
    if not script_path.is_file():
        raise FileNotFoundError(f"Sculta script not found: {script_path}")
    out_glb = Path(out_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    cmd = [*resolve_sculta_cmd(sculta_bin), "eval", "--scene", "--json", "--out", str(out_glb)]
    cmd.append("--strict" if strict else "--no-strict")
    if critique:
        cmd.append("--critique")
    if unit:
        cmd += ["--unit", unit]
    if render_png is not None:
        Path(render_png).parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--render", str(render_png), "--view", render_view, "--size", str(render_size)]
    if draw_svg is not None:
        Path(draw_svg).parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--draw", str(draw_svg)]
    cmd.append(str(script_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    report: dict[str, Any] = {}
    if proc.stdout.strip():
        try:
            report = _extract_json_payload(proc.stdout)
        except json.JSONDecodeError:
            report = {"raw_stdout": proc.stdout}

    if proc.returncode != 0 or report.get("ok") is False:
        err = report.get("error") or proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise ScultaError(f"Sculta eval failed (rc={proc.returncode}): {err}")
    if not out_glb.is_file():
        raise ScultaError(f"Sculta succeeded but did not write expected GLB: {out_glb}")

    lint = report.get("lint") or {}
    findings = list(lint.get("findings") or [])
    contacts = list(lint.get("contacts") or [])
    if fail_on_critique and findings:
        summary = "; ".join(
            f"[{f.get('severity', '?')}|{f.get('code', '?')}] {f.get('part', '')}: {f.get('message', '')}"
            for f in findings
        )
        raise ScultaCritiqueError(f"Sculta critique blocked export ({len(findings)} findings): {summary}")

    return ScultaRun(
        glb_path=out_glb,
        report=report,
        findings=findings,
        contacts=contacts,
        elapsed_ms=report.get("elapsed_ms"),
        cmd=cmd,
    )


# ---------------------------------------------------------------- GLB / glTF loader (pure numpy)
def _quat_matrix(q: list[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    rot = _quat_matrix(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    scale = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    m[:3, :3] = rot * scale[None, :]
    m[:3, 3] = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    return m


def _sanitize_prim_name(name: str, fallback: str = "part") -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not clean:
        clean = fallback
    if clean[0].isdigit():
        clean = f"p_{clean}"
    return clean


def _parse_glb_bytes(raw: bytes) -> tuple[dict[str, Any], list[bytes]]:
    if len(raw) < 12:
        raise ValueError("Invalid GLB: file shorter than 12-byte header")
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: 0x{magic:08x}")
    if version != 2:
        raise ValueError(f"Unsupported GLB version: {version}")
    if total_len > len(raw):
        raise ValueError(f"Truncated GLB: header declares {total_len} bytes, file has {len(raw)}")

    doc: dict[str, Any] | None = None
    bin_chunk: bytes | None = None
    off = 12
    while off + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, off)
        off += 8
        chunk_data = raw[off : off + chunk_len]
        off += chunk_len
        if chunk_type == GLB_CHUNK_JSON:
            doc = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == GLB_CHUNK_BIN:
            bin_chunk = chunk_data
    if doc is None:
        raise ValueError("Invalid GLB: missing JSON chunk")
    buffers: list[bytes] = []
    for i, buf_desc in enumerate(doc.get("buffers", [])):
        uri = buf_desc.get("uri")
        if uri is None:
            if i == 0 and bin_chunk is not None:
                buffers.append(bin_chunk)
            else:
                raise ValueError(f"GLB buffer {i} has no URI and no BIN chunk")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            raise ValueError(f"External buffer URI {uri!r} not supported inside binary GLB")
    return doc, buffers


def _read_accessor(doc: dict[str, Any], buffers: list[bytes], acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    dt = np.dtype(GLTF_COMPONENTS[acc["componentType"]])
    width = GLTF_WIDTHS[acc["type"]]
    count = int(acc["count"])
    if count == 0:
        return np.zeros((0, width), dtype=dt)
    if "bufferView" not in acc:
        arr = np.zeros((count, width), dtype=dt)
    else:
        bv = doc["bufferViews"][acc["bufferView"]]
        elem_bytes = dt.itemsize * width
        stride = int(bv.get("byteStride") or elem_bytes)
        start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        span = stride * (count - 1) + elem_bytes
        raw = np.frombuffer(buffers[bv["buffer"]], dtype=np.uint8, count=span, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(count, elem_bytes), strides=(stride, 1))
        arr = np.ascontiguousarray(rows).view(dt).reshape(count, width)
    if acc.get("normalized"):
        scale = float(np.iinfo(dt).max)
        arr = arr.astype(np.float64) / scale
        if dt.kind == "i":
            arr = np.maximum(arr, -1.0)
    return arr


def _extract_gltf_image(
    doc: dict[str, Any],
    img_idx: int,
    buffers: list[bytes],
    base_dir: Path | None = None,
) -> tuple[bytes | None, str]:
    images = doc.get("images") or []
    if not (0 <= img_idx < len(images)):
        return None, "png"
    img = images[img_idx]
    mime = str(img.get("mimeType") or "").lower()
    raw: bytes | None = None
    if "bufferView" in img:
        bv = doc["bufferViews"][img["bufferView"]]
        start = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        raw = buffers[bv["buffer"]][start : start + length]
    elif "uri" in img:
        uri = str(img["uri"])
        if uri.startswith("data:"):
            header, b64 = uri.split(",", 1)
            if not mime and ";" in header:
                mime = header[5:].split(";", 1)[0].lower()
            raw = base64.b64decode(b64)
        elif base_dir is not None:
            rel_uri = unquote(uri)
            cand = base_dir / rel_uri
            if not cand.is_file():
                cand = base_dir / uri
            if cand.is_file():
                raw = cand.read_bytes()
                if not mime:
                    ext_from_uri = cand.suffix.lstrip(".").lower()
                    if ext_from_uri in ("png", "jpg", "jpeg", "webp"):
                        mime = f"image/{'jpeg' if ext_from_uri == 'jpg' else ext_from_uri}"
    if not raw:
        return None, "png"
    if "jpeg" in mime or "jpg" in mime or raw.startswith(b"\xff\xd8"):
        ext = "jpg"
    elif "webp" in mime or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"):
        # Convert WebP to PNG so Isaac Sim RTX / OpenImageIO / QuickLook USDZ readers never choke on WebP.
        try:
            import io

            from PIL import Image

            buf = io.BytesIO()
            Image.open(io.BytesIO(raw)).convert("RGBA").save(buf, format="PNG")
            raw = buf.getvalue()
            ext = "png"
        except Exception:
            ext = "webp"
    else:
        ext = "png"
    return raw, ext


def _parse_gltf_material(
    doc: dict[str, Any],
    mat_idx: int | None,
    fallback_name: str,
    buffers: list[bytes] | None = None,
    base_dir: Path | None = None,
) -> MaterialSpec:
    if mat_idx is None:
        return MaterialSpec(name=fallback_name)
    m = doc["materials"][mat_idx]
    pbr = m.get("pbrMetallicRoughness") or {}
    base = pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])
    ext = m.get("extensions") or {}
    trans = float((ext.get("KHR_materials_transmission") or {}).get("transmissionFactor", 0.0))
    emissive = m.get("emissiveFactor", [0.0, 0.0, 0.0])
    tex_bytes: bytes | None = None
    tex_ext = "png"
    bct = pbr.get("baseColorTexture")
    if isinstance(bct, dict) and buffers is not None:
        tex_idx = bct.get("index")
        textures = doc.get("textures") or []
        if isinstance(tex_idx, int) and 0 <= tex_idx < len(textures):
            src_idx = textures[tex_idx].get("source")
            if isinstance(src_idx, int):
                tex_bytes, tex_ext = _extract_gltf_image(doc, src_idx, buffers, base_dir=base_dir)
    return MaterialSpec(
        name=_sanitize_prim_name(m.get("name") or fallback_name, fallback_name),
        rgb=(float(base[0]), float(base[1]), float(base[2])),
        alpha=float(base[3]) if len(base) > 3 else 1.0,
        roughness=float(pbr.get("roughnessFactor", 0.45)),
        metallic=float(pbr.get("metallicFactor", 0.0)),
        transmission=trans,
        emissive=(float(emissive[0]), float(emissive[1]), float(emissive[2])),
        double_sided=bool(m.get("doubleSided", False)),
        base_color_texture=tex_bytes,
        base_color_ext=tex_ext,
    )


def load_glb(path: Path, *, primary_part: str | None = None) -> dict[str, PartMesh]:
    """Load a `.glb` (or `.gltf`) into an ordered dict of Z-up metre `PartMesh`es.

    The primary visual mesh is always mapped to key `"model"` and ordered FIRST, satisfying
    OpenFlywheel's `/root/visual/model` loader contract.
    """
    path = Path(path)
    if path.suffix.lower() == ".glb":
        doc, buffers = _parse_glb_bytes(path.read_bytes())
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        buffers = []
        for b in doc.get("buffers", []):
            uri = b["uri"]
            if uri.startswith("data:"):
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                buffers.append((path.parent / uri).read_bytes())

    raw_parts: list[PartMesh] = []
    seen_names: dict[str, int] = {}
    mat_idx_to_spec: dict[int, MaterialSpec] = {}
    used_mat_names: set[str] = set()

    def _resolve_material(mat_idx: int | None, fallback_name: str) -> MaterialSpec:
        if mat_idx is not None and mat_idx in mat_idx_to_spec:
            return mat_idx_to_spec[mat_idx]
        spec = _parse_gltf_material(doc, mat_idx, fallback_name, buffers=buffers, base_dir=path.parent)
        base = spec.name
        uniq = base
        suffix = 1
        while uniq in used_mat_names:
            uniq = f"{base}_{suffix}"
            suffix += 1
        used_mat_names.add(uniq)
        if uniq != spec.name:
            spec = MaterialSpec(
                name=uniq,
                rgb=spec.rgb,
                alpha=spec.alpha,
                roughness=spec.roughness,
                metallic=spec.metallic,
                transmission=spec.transmission,
                emissive=spec.emissive,
                double_sided=spec.double_sided,
                mdl_override=spec.mdl_override,
                base_color_texture=spec.base_color_texture,
                base_color_ext=spec.base_color_ext,
            )
        if mat_idx is not None:
            mat_idx_to_spec[mat_idx] = spec
        return spec

    def walk(ni: int, parent: np.ndarray) -> None:
        node = doc["nodes"][ni]
        mat4 = parent @ _node_matrix(node)
        if "mesh" in node:
            mesh_desc = doc["meshes"][node["mesh"]]
            base_name = node.get("name") or mesh_desc.get("name") or f"part_{ni}"
            prims = mesh_desc.get("primitives", [])
            for pi, prim in enumerate(prims):
                if prim.get("mode", 4) != 4:
                    continue
                attrs = prim["attributes"]
                pts = _read_accessor(doc, buffers, attrs["POSITION"]).astype(np.float64)
                if len(pts) == 0:
                    continue
                nrm = _read_accessor(doc, buffers, attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else None
                uv = (
                    _read_accessor(doc, buffers, attrs["TEXCOORD_0"]).astype(np.float64)
                    if "TEXCOORD_0" in attrs
                    else None
                )
                if "indices" in prim:
                    idx = _read_accessor(doc, buffers, prim["indices"]).reshape(-1, 3).astype(np.int64)
                else:
                    idx = np.arange(len(pts), dtype=np.int64).reshape(-1, 3)

                # Apply node world transform in glTF space, then convert Y-up -> Z-up.
                pts_w = pts @ mat4[:3, :3].T + mat4[:3, 3]
                det = float(np.linalg.det(mat4[:3, :3]))
                if det < 0:
                    idx = idx[:, [0, 2, 1]]
                pts_z = pts_w @ Y_UP_TO_Z_UP.T

                nrm_z = None
                if nrm is not None:
                    lin = mat4[:3, :3]
                    inv_t = (np.linalg.inv(lin) if abs(det) > 1e-12 else np.linalg.pinv(lin)).T
                    nrm_w = nrm @ inv_t.T
                    nrm_z = nrm_w @ Y_UP_TO_Z_UP.T
                    norms = np.linalg.norm(nrm_z, axis=1, keepdims=True)
                    nrm_z = nrm_z / np.maximum(norms, 1e-12)

                uv_usd = None
                if uv is not None:
                    uv_usd = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])

                raw_name = base_name if len(prims) == 1 else f"{base_name}_{pi}"
                sanitized = _sanitize_prim_name(raw_name, f"part_{len(raw_parts)}")
                if sanitized in seen_names:
                    seen_names[sanitized] += 1
                    sanitized = f"{sanitized}_{seen_names[sanitized]}"
                else:
                    seen_names[sanitized] = 0

                mat_spec = _resolve_material(prim.get("material"), f"Mat_{sanitized}")
                raw_parts.append(
                    PartMesh(
                        name=sanitized,
                        points=pts_z,
                        triangles=idx,
                        normals=nrm_z,
                        uv=uv_usd,
                        material=mat_spec,
                    )
                )
        for child_i in node.get("children", []):
            walk(child_i, mat4)

    scenes = doc.get("scenes") or []
    if not scenes:
        raise ValueError("GLB contains no scenes")
    scene = scenes[doc.get("scene", 0)]
    for root_ni in scene.get("nodes", []):
        walk(root_ni, np.eye(4, dtype=np.float64))

    if not raw_parts:
        raise ValueError(f"No triangle mesh primitives found in {path}")

    # Pick primary visual mesh -> must be named "model" and come FIRST.
    chosen_idx = None
    if primary_part:
        target = _sanitize_prim_name(primary_part)
        for i, p in enumerate(raw_parts):
            if p.name == primary_part or p.name == target:
                chosen_idx = i
                break
        if chosen_idx is None:
            names = [p.name for p in raw_parts]
            raise ValueError(f"Primary part {primary_part!r} not found in GLB parts: {names}")
    else:
        for i, p in enumerate(raw_parts):
            if p.name == "model":
                chosen_idx = i
                break
        if chosen_idx is None:
            # Largest bounding box volume wins as primary body mesh.
            chosen_idx = int(np.argmax([float(np.prod(np.maximum(np.ptp(p.points, axis=0), 1e-6))) for p in raw_parts]))

    ordered: dict[str, PartMesh] = {}
    primary = raw_parts[chosen_idx]
    ordered["model"] = PartMesh(
        name="model",
        points=primary.points,
        triangles=primary.triangles,
        normals=primary.normals,
        uv=primary.uv,
        material=primary.material,
    )
    for i, p in enumerate(raw_parts):
        if i == chosen_idx:
            continue
        key = p.name if p.name != "model" else f"part_{i}"
        while key in ordered:
            key = f"{key}_{i}"
        ordered[key] = PartMesh(
            name=key,
            points=p.points,
            triangles=p.triangles,
            normals=p.normals,
            uv=p.uv,
            material=p.material,
        )
    return ordered


# ---------------------------------------------------------------- Geometry & normals helpers
def signed_volume(pts: np.ndarray, tris: np.ndarray) -> float:
    """Signed volume of a closed triangle mesh (positive = outward CCW winding)."""
    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def crease_normals(pts: np.ndarray, tris: np.ndarray, angle_deg: float = 35.0) -> np.ndarray:
    """Face-varying crease normals matching make_basket_cream.py."""
    fn = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    un = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    cv = tris.reshape(-1)
    cf = np.repeat(np.arange(len(tris)), 3)
    order = np.argsort(cv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(cv[order])) + 1]
    counts = np.diff(np.r_[starts, len(cv)])
    grp = np.repeat(np.arange(len(counts)), counts)
    reps = counts[grp]
    a = np.repeat(np.arange(len(cv)), reps)
    b = starts[grp[a]] + np.arange(len(a)) - np.repeat(np.cumsum(reps) - reps, reps)
    fa, fb = cf[order[a]], cf[order[b]]
    keep = np.einsum("ij,ij->i", un[fa], un[fb]) > np.cos(np.radians(angle_deg))
    tgt = order[a][keep]
    acc = np.stack([np.bincount(tgt, fn[fb[keep], k], minlength=len(cv)) for k in range(3)], axis=1)
    return acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-20)


# ---------------------------------------------------------------- PhysX collision hull builders
def _unique_points(pts: np.ndarray, decimals: int = 6) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) == 0:
        return arr.reshape(0, 3)
    _, idx = np.unique(np.round(arr, decimals), axis=0, return_index=True)
    return arr[np.sort(idx)]


def snap_flat_bottom(hull_pts: np.ndarray, z_floor: float, plane_tol: float = FLAT_BOTTOM_TOL) -> np.ndarray:
    """Enforce PhysX flat-bottom plane tolerance: no vertex strictly in (1e-6, plane_tol) above z_floor."""
    pts = np.asarray(hull_pts, dtype=np.float64).copy()
    orig_span = float(np.ptp(pts[:, 2])) if len(pts) else 0.0
    dz = pts[:, 2] - z_floor
    band = (dz > 1e-6) & (dz < plane_tol)
    if np.any(band):
        # Snap points close to the floor down to z_floor; lift points near the top of the band up to plane_tol.
        snap_down = band & (dz < 0.5 * plane_tol)
        snap_up = band & ~snap_down
        pts[snap_down, 2] = z_floor
        pts[snap_up, 2] = z_floor + plane_tol
        # Guard against collapsing an ultra-thin hull whose entire Z range lay inside the band.
        if orig_span > 1e-5 and float(np.ptp(pts[:, 2])) < 1e-5:
            lo_orig = float(np.min(hull_pts[:, 2]))
            hi_orig = float(np.max(hull_pts[:, 2]))
            mid_orig = 0.5 * (lo_orig + hi_orig)
            pts[hull_pts[:, 2] <= mid_orig, 2] = z_floor
            pts[hull_pts[:, 2] > mid_orig, 2] = z_floor + plane_tol
    # Snap tiny numerical noise below z_floor to exact z_floor.
    pts[np.abs(pts[:, 2] - z_floor) <= 1e-6, 2] = z_floor
    return _unique_points(pts)


def cap_hull_vertices(
    pts: np.ndarray,
    *,
    max_verts: int = HULL_MAX_VERTS,
    z_floor: float | None = None,
) -> np.ndarray:
    """Compute a convex hull vertex set guaranteed to have <= max_verts unique points.

    Preserves extreme points on the bottom support plane (when touching z_floor) so
    decimation never rounds off a flat base.
    """
    uniq = _unique_points(pts)
    if len(uniq) < 4:
        raise ValueError(f"Need at least 4 non-coplanar points for a convex hull, got {len(uniq)}")
    hull = ConvexHull(uniq)
    hv = uniq[hull.vertices]
    if len(hv) <= max_verts:
        return snap_flat_bottom(hv, z_floor) if z_floor is not None else hv

    selected_idx: list[int] = []
    selected_set: set[int] = set()

    def add_idx(i: int) -> None:
        if i not in selected_set and len(selected_idx) < max_verts:
            selected_set.add(i)
            selected_idx.append(i)

    # 1. Preserve bottom-plane 2D hull corners (keeps base rock-solid flat).
    z_min = float(hv[:, 2].min()) if z_floor is None else z_floor
    bot_mask = np.abs(hv[:, 2] - z_min) < 1e-5
    bot_indices = np.flatnonzero(bot_mask)
    if len(bot_indices) >= 3:
        try:
            bot_2d = ConvexHull(hv[bot_indices, :2])
            b_verts = bot_indices[bot_2d.vertices]
            if len(b_verts) > max_verts // 2:
                step = max(1, len(b_verts) // (max_verts // 2))
                b_verts = b_verts[::step]
            for bi in b_verts:
                add_idx(int(bi))
        except Exception:
            for bi in bot_indices[: max_verts // 4]:
                add_idx(int(bi))

    # 2. Preserve 6 axis extremes.
    for axis in range(3):
        add_idx(int(np.argmin(hv[:, axis])))
        add_idx(int(np.argmax(hv[:, axis])))

    # 3. Greedy farthest-point sampling for the remaining budget.
    if not selected_idx:
        add_idx(0)
    while len(selected_idx) < max_verts:
        chosen = hv[selected_idx]
        d2 = np.min(((hv[:, None, :] - chosen[None, :, :]) ** 2).sum(axis=2), axis=1)
        d2[selected_idx] = -1.0
        nxt = int(np.argmax(d2))
        if d2[nxt] <= 0.0:
            break
        add_idx(nxt)

    out = hv[selected_idx]
    if z_floor is not None:
        out = snap_flat_bottom(out, z_floor)
    # Re-hull to drop any interior points.
    final_hull = ConvexHull(out)
    final_pts = out[final_hull.vertices]
    assert len(final_pts) <= max_verts
    return final_pts


def _slice_mesh_segments_z(pts: np.ndarray, tris: np.ndarray, z: float) -> np.ndarray:
    """Intersect a closed triangle mesh with horizontal plane Z = z.

    Returns (S, 2, 2) float64 array of 2D line segments [(x0, y0), (x1, y1)].
    Works identically on sparse B-rep meshes with zero mid-height vertices.
    """
    if len(tris) == 0:
        return np.zeros((0, 2, 2), dtype=np.float64)
    z_eff = float(z) + 1.37e-7
    v = pts[tris]  # (F, 3, 3)
    vz = v[:, :, 2]
    above = vz > z_eff
    cnt = above.sum(axis=1)
    straddle = (cnt == 1) | (cnt == 2)
    if not np.any(straddle):
        return np.zeros((0, 2, 2), dtype=np.float64)

    vs = v[straddle]  # (S, 3, 3)
    ab = above[straddle]  # (S, 3)
    lone_val = cnt[straddle] == 1  # True when 1 vertex is above, False when 1 vertex is below
    is_lone = ab == lone_val[:, None]  # exactly one True per row
    lone_idx = np.argmax(is_lone, axis=1)
    idx_b = (lone_idx + 1) % 3
    idx_c = (lone_idx + 2) % 3
    rows = np.arange(len(vs))

    p_lone = vs[rows, lone_idx]
    p_b = vs[rows, idx_b]
    p_c = vs[rows, idx_c]

    tb = (z_eff - p_lone[:, 2]) / (p_b[:, 2] - p_lone[:, 2])
    tc = (z_eff - p_lone[:, 2]) / (p_c[:, 2] - p_lone[:, 2])
    q_b = p_lone[:, :2] + tb[:, None] * (p_b[:, :2] - p_lone[:, :2])
    q_c = p_lone[:, :2] + tc[:, None] * (p_c[:, :2] - p_lone[:, :2])
    return np.stack([q_b, q_c], axis=1)


def _slice_cavity_2d(
    segs: np.ndarray,
    lo_xy: np.ndarray,
    hi_xy: np.ndarray,
    grid_n: int = 96,
) -> tuple[tuple[float, float], float, float] | None:
    """Rasterize 2D slice segments via exact ray parity and locate the largest enclosed cavity via EDT.

    Returns ((cx, cy), inscribed_radius, outer_footprint_area_m2) or None if no enclosed cavity exists
    at this slice height.
    """
    if len(segs) < 3:
        return None
    span = np.maximum(hi_xy - lo_xy, 1e-4)
    pad = 0.06 * float(np.max(span))
    xs = np.linspace(float(lo_xy[0]) - pad, float(hi_xy[0]) + pad, grid_n)
    ys = np.linspace(float(lo_xy[1]) - pad, float(hi_xy[1]) + pad, grid_n)
    dx_cell = float(xs[1] - xs[0])
    dy_cell = float(ys[1] - ys[0])

    x0, y0 = segs[:, 0, 0], segs[:, 0, 1]
    x1, y1 = segs[:, 1, 0], segs[:, 1, 1]
    solid = np.zeros((grid_n, grid_n), dtype=bool)
    for iy, y in enumerate(ys):
        cross = (y0 > y) != (y1 > y)
        if not np.any(cross):
            continue
        xc = x0[cross] + (y - y0[cross]) * (x1[cross] - x0[cross]) / (y1[cross] - y0[cross])
        # Vectorized parity count of crossings strictly to the right of each xs[ix]
        cnt = (xc[None, :] > xs[:, None]).sum(axis=1)
        solid[iy, :] = (cnt & 1) == 1

    # Also rasterize slice segments as an 8-connected barrier so thin walls (< 1 grid cell, e.g. 2 mm
    # walls on a 360 mm basket) never leak 4-connected air flood-fill.
    seg_lens = np.hypot(x1 - x0, y1 - y0)
    max_len = float(np.max(seg_lens)) if len(seg_lens) else 0.0
    n_steps = int(min(128, max(4, np.ceil(2.5 * max_len / max(min(dx_cell, dy_cell), 1e-6)))))
    ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]
    sx = x0[:, None] + ts * (x1 - x0)[:, None]
    sy = y0[:, None] + ts * (y1 - y0)[:, None]
    ix_s = np.clip(np.rint((sx - xs[0]) / max(dx_cell, 1e-9)).astype(np.int64), 0, grid_n - 1)
    iy_s = np.clip(np.rint((sy - ys[0]) / max(dy_cell, 1e-9)).astype(np.int64), 0, grid_n - 1)
    solid[iy_s, ix_s] = True

    air = ~solid
    labels, n_comp = ndimage.label(air)
    if n_comp <= 1:
        return None
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    best_mask = None
    best_area = 0
    for cid in range(1, n_comp + 1):
        if cid in border_labels:
            continue
        m = labels == cid
        area = int(m.sum())
        if area > best_area:
            best_area = area
            best_mask = m
    if best_mask is None or best_area < 6:
        return None
    exterior_mask = np.isin(labels, list(border_labels)) if border_labels else np.zeros_like(solid)
    outer_area_m2 = float((~exterior_mask).sum()) * dx_cell * dy_cell
    edt = ndimage.distance_transform_edt(best_mask, sampling=(dy_cell, dx_cell))
    r_in = float(edt.max())
    if r_in < 0.002:
        return None
    # Elongated cavities (rectangles, stadiums) have a flat EDT maximum ridge rather than a unique peak;
    # averaging all ridge pixels recovers the geometric center instead of biasing to the min-X/min-Y end.
    ridge_tol = max(1e-6, 0.02 * r_in, 0.5 * min(dx_cell, dy_cell))
    ry, rx = np.nonzero(edt >= r_in - ridge_tol)
    cx = float(np.mean(xs[rx]))
    cy = float(np.mean(ys[ry]))

    # Sub-pixel refinement against exact 2D slice segments eliminates raster-grid quantization.
    ang_ref = np.arange(36, dtype=np.float64) * (2.0 * np.pi / 36.0) + 1e-4
    for _ in range(2):
        r_hit, _ = _ray_sectors_from_center(segs, (cx, cy), n_sectors=36, angle_offset=1e-4)
        valid = np.isfinite(r_hit)
        if int(valid.sum()) < 28:
            break
        hx = cx + r_hit[valid] * np.cos(ang_ref[valid])
        hy = cy + r_hit[valid] * np.sin(ang_ref[valid])
        nx = 0.5 * (float(hx.min()) + float(hx.max()))
        ny = 0.5 * (float(hy.min()) + float(hy.max()))
        ix_n = int(np.clip(np.rint((nx - xs[0]) / max(dx_cell, 1e-9)), 0, grid_n - 1))
        iy_n = int(np.clip(np.rint((ny - ys[0]) / max(dy_cell, 1e-9)), 0, grid_n - 1))
        if best_mask[iy_n, ix_n]:
            cx, cy = nx, ny
        else:
            break
    return (cx, cy), r_in, outer_area_m2


def _ray_sectors_from_center(
    segs: np.ndarray,
    center_xy: tuple[float, float],
    n_sectors: int = 36,
    *,
    angle_offset: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast `n_sectors` rays from `center_xy` against 2D slice segments.

    Returns (r_in (n_sectors,), r_out (n_sectors,)) with NaN where a sector has < 1 or < 2 crossings.
    For a hollow wall around `center_xy`, crossing #1 is the exact inner wall and crossing #2 is the
    exact outer body wall (immune to a separate handle loop at crossings #3/#4).
    """
    r_in = np.full(n_sectors, np.nan, dtype=np.float64)
    r_out = np.full(n_sectors, np.nan, dtype=np.float64)
    if len(segs) == 0:
        return r_in, r_out
    cx, cy = center_xy
    p0 = segs[:, 0, :] - np.array([cx, cy])
    dp = segs[:, 1, :] - segs[:, 0, :]
    step = 2.0 * np.pi / n_sectors
    off = 0.5 * step if angle_offset is None else float(angle_offset)
    angles = np.arange(n_sectors, dtype=np.float64) * step + off
    for k, ang in enumerate(angles):
        dx, dy = float(np.cos(ang)), float(np.sin(ang))
        # Solve t * [dx, dy] = p0 + u * dp  ->  denom = dx * dp_y - dy * dp_x
        denom = dx * dp[:, 1] - dy * dp[:, 0]
        ok = np.abs(denom) > 1e-12
        if not np.any(ok):
            continue
        inv_d = 1.0 / denom[ok]
        p0_ok = p0[ok]
        dp_ok = dp[ok]
        t = (p0_ok[:, 0] * dp_ok[:, 1] - p0_ok[:, 1] * dp_ok[:, 0]) * inv_d
        u = (p0_ok[:, 0] * dy - p0_ok[:, 1] * dx) * inv_d
        hits = t[(t > 1e-6) & (u >= -1e-6) & (u <= 1.0 + 1e-6)]
        if len(hits) == 0:
            continue
        hits.sort()
        # Deduplicate hits on shared vertices between adjacent segments
        dedup = [float(hits[0])]
        for hval in hits[1:]:
            if float(hval) - dedup[-1] > 5e-5:
                dedup.append(float(hval))
        r_in[k] = dedup[0]
        if len(dedup) >= 2:
            r_out[k] = dedup[1]
    return r_in, r_out


def _ray_vertical_hits_z(
    pts: np.ndarray,
    tris: np.ndarray,
    xy: np.ndarray,
    z_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast vertical rays at `xy` (K, 2) against mesh triangles below `z_max`.

    Returns (top_z_hits, bot_z_hits) for all rays that struck at least one triangle.
    """
    if len(tris) == 0 or len(xy) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    t0, t1, t2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    keep = np.minimum(np.minimum(t0[:, 2], t1[:, 2]), t2[:, 2]) <= z_max
    t0, t1, t2 = t0[keep], t1[keep], t2[keep]
    if len(t0) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    lo, hi = xy.min(axis=0) - 1e-6, xy.max(axis=0) + 1e-6
    in_box = (
        (np.maximum(np.maximum(t0[:, 0], t1[:, 0]), t2[:, 0]) >= lo[0])
        & (np.minimum(np.minimum(t0[:, 0], t1[:, 0]), t2[:, 0]) <= hi[0])
        & (np.maximum(np.maximum(t0[:, 1], t1[:, 1]), t2[:, 1]) >= lo[1])
        & (np.minimum(np.minimum(t0[:, 1], t1[:, 1]), t2[:, 1]) <= hi[1])
    )
    t0, t1, t2 = t0[in_box], t1[in_box], t2[in_box]
    if len(t0) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    v0 = t2[:, :2] - t0[:, :2]
    v1 = t1[:, :2] - t0[:, :2]
    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(denom) > 1e-14
    t0, t1, t2, v0, v1, denom = t0[ok], t1[ok], t2[ok], v0[ok], v1[ok], denom[ok]
    top_hits: list[float] = []
    bot_hits: list[float] = []
    for px, py in xy:
        v2x, v2y = px - t0[:, 0], py - t0[:, 1]
        u = (v2x * v1[:, 1] - v1[:, 0] * v2y) / denom
        v = (v0[:, 0] * v2y - v2x * v0[:, 1]) / denom
        m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
        if np.any(m):
            zh = t0[m, 2] + u[m] * (t2[m, 2] - t0[m, 2]) + v[m] * (t1[m, 2] - t0[m, 2])
            zb = zh[zh <= z_max]
            if len(zb):
                top_hits.append(float(zb.max()))
                bot_hits.append(float(zb.min()))
    return np.asarray(top_hits, dtype=np.float64), np.asarray(bot_hits, dtype=np.float64)


def _analyze_hollow_mesh(pts: np.ndarray, tris: np.ndarray | None) -> dict[str, Any]:
    """Analyze a Z-up mesh using exact horizontal cross-section slicing to detect hollow cavity,
    true cavity axis `(cx, cy)` (unbiased by handles/spouts), polar vs rect shape, and floor presence."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ext = hi - lo
    z0, h = float(lo[2]), float(ext[2])
    cx_box, cy_box = float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0)

    if tris is not None and len(tris) >= 4 and h > 1e-4:
        bbox_area = max(float(ext[0] * ext[1]), 1e-9)
        ang_step = 2.0 * np.pi / 36.0
        centers: list[tuple[float, float]] = []
        r_in_cvs: list[float] = []
        r_in_ratios: list[float] = []
        r_in_meds: list[float] = []
        eff_bboxes: list[float] = []
        for frac in (0.22, 0.36, 0.50, 0.64, 0.78):
            segs = _slice_mesh_segments_z(pts, tris, z0 + frac * h)
            found = _slice_cavity_2d(segs, lo[:2], hi[:2], grid_n=96)
            if found is None:
                continue
            (cx_s, cy_s), _, outer_area_m2 = found
            r_in, _ = _ray_sectors_from_center(segs, (cx_s, cy_s), n_sectors=36)
            valid = np.isfinite(r_in)
            if int(valid.sum()) < 28:
                continue
            vals = r_in[valid]
            med = float(np.median(vals))
            if med < 0.003:
                continue
            # Reject localized recesses (e.g. mouse scroll-wheel well, adjacent button pockets, corner ports)
            # inside a solid body using exact 2D cavity area vs both slice outer footprint area and overall XY bbox.
            # Unlike 2nd-ray-crossing r_out, area ratio is immune to surrounding grooves, adjacent pockets, and
            # off-center recesses near outer walls.
            r_filled = np.where(valid, r_in, med)
            cav_area = 0.5 * float(np.sum(r_filled * np.roll(r_filled, -1) * np.sin(ang_step)))
            eff_slice = float(np.sqrt(cav_area / max(outer_area_m2, cav_area, 1e-12)))
            eff_bbox = float(np.sqrt(cav_area / max(bbox_area, cav_area, 1e-12)))
            if eff_slice < 0.40 or eff_bbox < 0.32:
                continue
            centers.append((cx_s, cy_s))
            r_in_meds.append(med)
            eff_bboxes.append(eff_bbox)
            r_in_cvs.append(float(np.std(vals) / max(np.mean(vals), 1e-6)))
            r_in_ratios.append(float(np.percentile(vals, 95) / max(np.percentile(vals, 5), 1e-6)))

        # A single isolated slice only counts as a hollow container if it spans a wide shallow dish/tray
        # (eff_bbox >= 0.55), preventing narrow domed-top dimples from triggering hollow-container hulls.
        if len(centers) == 1 and eff_bboxes[0] < 0.55:
            centers.clear()

        if centers:
            cx = float(np.median([c[0] for c in centers]))
            cy = float(np.median([c[1] for c in centers]))
            cv_in = float(np.median(r_in_cvs))
            ratio_in = float(np.median(r_in_ratios))
            r_in_med = float(np.median(r_in_meds))
            is_polar = (cv_in < 0.065) and (ratio_in < 1.18)

            # Probe the floor around (cx, cy) via vertical ray-triangle intersection.
            ang = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            r1 = min(0.20 * r_in_med, 0.008)
            r2 = min(0.45 * r_in_med, 0.018)
            probe_xy = np.vstack(
                [
                    np.array([[cx, cy]]),
                    np.column_stack([cx + r1 * np.cos(ang[:8]), cy + r1 * np.sin(ang[:8])]),
                    np.column_stack([cx + r2 * np.cos(ang), cy + r2 * np.sin(ang)]),
                ]
            )
            top_hits, bot_hits = _ray_vertical_hits_z(pts, tris, probe_xy, z0 + 0.75 * h)
            hit_frac = len(top_hits) / float(len(probe_xy))
            has_floor = hit_frac >= 0.30
            if has_floor:
                floor_top_rel = float(np.percentile(top_hits, 80)) - z0
                floor_bot_rel = float(np.percentile(bot_hits, 20)) - z0
                floor_top_rel = float(np.clip(floor_top_rel, FLAT_BOTTOM_TOL, 0.50 * h))
                floor_bot_rel = float(np.clip(floor_bot_rel, 0.0, max(floor_top_rel - 0.001, 0.0)))
            else:
                floor_top_rel = 0.0
                floor_bot_rel = 0.0

            return {
                "is_hollow": True,
                "is_polar": is_polar,
                "cx": cx,
                "cy": cy,
                "has_floor": has_floor,
                "floor_top_rel": floor_top_rel,
                "floor_bot_rel": floor_bot_rel,
                "r_in_med": r_in_med,
                "radial_cv": cv_in,
                "cavity_ratio": ratio_in,
            }
        # Mesh had triangles and no enclosed cavity in any mid-height slice -> solid!
        return {
            "is_hollow": False,
            "is_polar": False,
            "cx": cx_box,
            "cy": cy_box,
            "has_floor": True,
            "floor_top_rel": 0.0,
            "floor_bot_rel": 0.0,
            "r_in_med": 0.0,
            "radial_cv": 1.0,
            "cavity_ratio": 1.0,
        }

    # Vertex-only fallback when triangles are not supplied.
    dx, dy = pts[:, 0] - cx_box, pts[:, 1] - cy_box
    r = np.hypot(dx, dy)
    z_norm = (pts[:, 2] - z0) / max(h, 1e-6)
    upper = z_norm >= 0.30
    if not np.any(upper):
        return {
            "is_hollow": False,
            "is_polar": False,
            "cx": cx_box,
            "cy": cy_box,
            "has_floor": True,
            "floor_top_rel": 0.0,
            "floor_bot_rel": 0.0,
        }
    core_thresh = 0.25 * min(ext[0], ext[1]) / 2.0
    core_frac = float(np.mean(r[upper] < core_thresh))
    is_hollow = core_frac < 0.02
    aspect_xy = ext[0] / max(ext[1], 1e-6)
    is_polar = 0.88 <= aspect_xy <= 1.14
    core_pts = pts[r < max(core_thresh, 0.005)]
    has_floor = len(core_pts) > 0
    floor_top_rel = float(np.clip(np.max(core_pts[:, 2]) - z0, 0.003, 0.35 * h)) if has_floor else 0.0
    return {
        "is_hollow": is_hollow,
        "is_polar": is_polar,
        "cx": cx_box,
        "cy": cy_box,
        "has_floor": has_floor,
        "floor_top_rel": floor_top_rel,
        "floor_bot_rel": 0.0,
    }


def _detect_hollow_profile(pts: np.ndarray, tris: np.ndarray | None = None) -> tuple[bool, bool, dict[str, Any]]:
    """Inspect a Z-up mesh to classify solid vs hollow_polar vs hollow_rect.

    Returns (is_hollow, is_polar, stats_dict).
    """
    info = _analyze_hollow_mesh(pts, tris)
    return bool(info["is_hollow"]), bool(info["is_polar"]), info


def _rounded_rect_ring(a: float, b: float, r: float, n_corner: int = 6) -> np.ndarray:
    """CCW ring of a rounded rectangle with half-sizes (a, b) and corner radius r."""
    r = min(max(r, 0.001), a - 0.0005, b - 0.0005)
    pts = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t = np.linspace(k * np.pi / 2.0, (k + 1) * np.pi / 2.0, n_corner)
        for ti in t:
            pts.append((sx * (a - r) + r * np.cos(ti), sy * (b - r) + r * np.sin(ti)))
    return np.array(pts, dtype=np.float64)


def _infer_hollow_rect_params(
    pts: np.ndarray,
    *,
    tris: np.ndarray | None = None,
    floor_z: float | None = None,
    floor_thickness: float | None = None,
    wall_thickness: float | None = None,
    corner_radius: float | None = None,
) -> dict[str, Any]:
    """Measure bottom/top outer & inner dimensions of an open-top rectangular container from its mesh."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    z0, z1 = float(lo[2]), float(hi[2])
    h = z1 - z0
    info = _analyze_hollow_mesh(pts, tris)
    cx = float(info["cx"]) if info.get("is_hollow") else float((lo[0] + hi[0]) / 2.0)
    cy = float(info["cy"]) if info.get("is_hollow") else float((lo[1] + hi[1]) / 2.0)
    p = pts - np.array([cx, cy, z0])

    # Measure outer half-sizes near bottom and near top using mesh slices when available.
    bot_slab = p[p[:, 2] <= min(0.15 * h, 0.015)]
    top_slab = p[p[:, 2] >= max(0.85 * h, h - 0.015)]
    if len(bot_slab) < 4:
        bot_slab = p
    if len(top_slab) < 4:
        top_slab = p

    a_bot = float(np.max(np.abs(bot_slab[:, 0])))
    b_bot = float(np.max(np.abs(bot_slab[:, 1])))
    a_top = float(np.max(np.abs(top_slab[:, 0])))
    b_top = float(np.max(np.abs(top_slab[:, 1])))

    # Floor presence & height
    has_floor = bool(info.get("has_floor", True)) if floor_thickness is None else True
    if floor_z is not None and floor_thickness is not None:
        fz = float(floor_z)
        ft = float(floor_thickness)
    elif floor_thickness is not None:
        fz = 0.0
        ft = float(floor_thickness)
    elif tris is not None and len(tris) >= 4 and info.get("is_hollow"):
        if has_floor:
            fz = float(info["floor_bot_rel"])
            if fz < FLAT_BOTTOM_TOL:
                fz = 0.0
            ft = max(float(info["floor_top_rel"]) - fz, 0.0025)
        else:
            fz = 0.0
            ft = 0.0
    else:
        core = p[(np.abs(p[:, 0]) < 0.45 * a_bot) & (np.abs(p[:, 1]) < 0.45 * b_bot)]
        if len(core) > 0:
            core_z_lo = float(np.min(core[:, 2]))
            core_z_hi = float(np.max(core[:, 2]))
            fz = core_z_lo if core_z_lo >= FLAT_BOTTOM_TOL else 0.0
            ft = max(core_z_hi - fz, 0.0025)
        else:
            fz = 0.0
            ft = 0.005

    # Exact wall thickness from mid-height horizontal slice rays when triangles are available.
    if wall_thickness is not None:
        tw = float(wall_thickness)
    else:
        tw_est: list[float] = []
        if tris is not None and len(tris) >= 4:
            for frac in (0.30, 0.45, 0.60):
                segs = _slice_mesh_segments_z(pts, tris, z0 + frac * h)
                r_in_s, r_out_s = _ray_sectors_from_center(segs, (cx, cy), n_sectors=36)
                valid = np.isfinite(r_in_s) & np.isfinite(r_out_s) & (r_out_s > r_in_s)
                if int(valid.sum()) >= 12:
                    # Measure thickness on cardinal rays (nearly perpendicular to walls) to avoid corner obliquity.
                    diffs = (r_out_s - r_in_s)[valid]
                    tw_est.append(float(np.percentile(diffs, 25)))
        if tw_est:
            tw = float(np.clip(np.median(tw_est), 0.0015, 0.025))
        else:
            mid_slab = p[(p[:, 2] >= 0.30 * h) & (p[:, 2] <= 0.75 * h)]
            if len(mid_slab) < 4:
                mid_slab = p
            a_mid = float(np.max(np.abs(mid_slab[:, 0])))
            b_mid = float(np.max(np.abs(mid_slab[:, 1])))
            long_wall = mid_slab[(np.abs(mid_slab[:, 0]) < 0.30 * a_mid) & (np.abs(mid_slab[:, 1]) > 0.60 * b_mid)]
            if len(long_wall) >= 4:
                ys = np.abs(long_wall[:, 1])
                tw = float(np.clip(np.max(ys) - np.min(ys), 0.0020, 0.020))
            else:
                tw = 0.0030

    # Measure true inner cavity half-sizes from closed horizontal mesh slices so overhanging rim lips
    # do not falsely inflate the upper inner cavity into solid rim/grip walls.
    ai_bot = max(a_bot - tw, 0.002)
    bi_bot = max(b_bot - tw, 0.002)
    ai_top = max(a_top - tw, 0.002)
    bi_top = max(b_top - tw, 0.002)
    if wall_thickness is None and tris is not None and len(tris) >= 4:
        slice_zs: list[float] = []
        slice_ai: list[float] = []
        slice_bi: list[float] = []
        ang_c = np.arange(36, dtype=np.float64) * (2.0 * np.pi / 36.0) + 1e-4
        z_floor_clear = (fz + ft + 0.001) if has_floor else 0.001
        for frac in (0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.82, 0.90):
            z_rel = frac * h
            if z_rel <= z_floor_clear or z_rel >= h - 0.001:
                continue
            segs = _slice_mesh_segments_z(pts, tris, z0 + z_rel)
            if _slice_cavity_2d(segs, lo[:2], hi[:2], grid_n=64) is None:
                continue
            r_in_c, _ = _ray_sectors_from_center(segs, (cx, cy), n_sectors=36, angle_offset=1e-4)
            valid = np.isfinite(r_in_c)
            if int(valid.sum()) < 28:
                continue
            hx = r_in_c[valid] * np.cos(ang_c[valid])
            hy = r_in_c[valid] * np.sin(ang_c[valid])
            slice_zs.append(z_rel)
            slice_ai.append(0.5 * (float(hx.max()) - float(hx.min())))
            slice_bi.append(0.5 * (float(hy.max()) - float(hy.min())))
        if len(slice_zs) >= 2 and (slice_zs[-1] - slice_zs[0]) >= 0.15 * h:
            za_arr = np.asarray(slice_zs, dtype=np.float64)
            ka, ca = np.polyfit(za_arr, np.asarray(slice_ai, dtype=np.float64), 1)
            kb, cb = np.polyfit(za_arr, np.asarray(slice_bi, dtype=np.float64), 1)
            ai_bot = float(np.clip(ca, 0.002, a_bot - 0.001))
            bi_bot = float(np.clip(cb, 0.002, b_bot - 0.001))
            ai_top = float(np.clip(ka * h + ca, 0.002, a_top - 0.001))
            bi_top = float(np.clip(kb * h + cb, 0.002, b_top - 0.001))
        elif len(slice_zs) == 1:
            ai_bot = float(np.clip(slice_ai[0], 0.002, a_bot - 0.001))
            bi_bot = float(np.clip(slice_bi[0], 0.002, b_bot - 0.001))
            ai_top = float(np.clip(slice_ai[0], 0.002, a_top - 0.001))
            bi_top = float(np.clip(slice_bi[0], 0.002, b_top - 0.001))

    # Estimate plan corner radius from bottom slab corner diagonal inset.
    if corner_radius is not None:
        r_corner = float(corner_radius)
    else:
        q1 = bot_slab[(bot_slab[:, 0] > 0.5 * a_bot) & (bot_slab[:, 1] > 0.5 * b_bot)]
        if len(q1) >= 4:
            diag = q1[:, 0] + q1[:, 1]
            idx_max = int(np.argmax(diag))
            gap = (a_bot - float(q1[idx_max, 0])) + (b_bot - float(q1[idx_max, 1]))
            r_corner = float(np.clip(gap / (2.0 - np.sqrt(2.0)), 0.002, 0.35 * min(a_bot, b_bot)))
        else:
            r_corner = 0.015

    return {
        "cx": cx,
        "cy": cy,
        "z0": z0,
        "h": h,
        "a_bot": a_bot,
        "b_bot": b_bot,
        "a_top": a_top,
        "b_top": b_top,
        "ai_bot": ai_bot,
        "bi_bot": bi_bot,
        "ai_top": ai_top,
        "bi_top": bi_top,
        "has_floor": has_floor,
        "fz": fz,
        "ft": ft,
        "tw": tw,
        "r_corner": r_corner,
    }


def build_hollow_rect_hulls(
    model_pts: np.ndarray,
    extra_parts: list[PartMesh] | None = None,
    *,
    model_tris: np.ndarray | None = None,
    floor_z: float | None = None,
    floor_thickness: float | None = None,
    wall_thickness: float | None = None,
    corner_radius: float | None = None,
    corner_staves: int = 4,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Generate PhysX-safe floor plate + perimeter wall staves for a hollow rounded-rect container.

    Returns (hulls, cavity_probes) in the same coordinate frame as `model_pts`.
    """
    p = _infer_hollow_rect_params(
        model_pts,
        tris=model_tris,
        floor_z=floor_z,
        floor_thickness=floor_thickness,
        wall_thickness=wall_thickness,
        corner_radius=corner_radius,
    )
    cx, cy, z0, h = p["cx"], p["cy"], p["z0"], p["h"]
    a_bot, b_bot, a_top, b_top = p["a_bot"], p["b_bot"], p["a_top"], p["b_top"]
    ai_bot, bi_bot, ai_top, bi_top = p["ai_bot"], p["bi_bot"], p["ai_top"], p["bi_top"]
    has_floor = bool(p["has_floor"])
    fz, ft, tw, r_c = p["fz"], p["ft"], p["tw"], p["r_corner"]

    # Ensure floor bottom respects PhysX plane tolerance.
    if 0.0 < fz < FLAT_BOTTOM_TOL:
        fz = 0.0
    z_floor_top = max(fz + ft, FLAT_BOTTOM_TOL) if has_floor else 0.0

    def sec_out(z_rel: float) -> tuple[float, float, float]:
        t = np.clip(z_rel / max(h, 1e-6), 0.0, 1.0)
        a = a_bot + (a_top - a_bot) * t
        b = b_bot + (b_top - b_bot) * t
        r = max(r_c, 0.002)
        return a, b, min(r, a - 0.001, b - 0.001)

    def sec_in(z_rel: float, extra_inset: float = 0.0) -> tuple[float, float, float]:
        t = np.clip(z_rel / max(h, 1e-6), 0.0, 1.0)
        a = ai_bot + (ai_top - ai_bot) * t - extra_inset
        b = bi_bot + (bi_top - bi_bot) * t - extra_inset
        r = max(r_c - tw - extra_inset, 0.002)
        return a, b, min(r, a - 0.001, b - 0.001)

    def ring3_in(z_rel: float, n_c: int = 6) -> np.ndarray:
        xy = _rounded_rect_ring(*sec_in(z_rel), n_corner=n_c)
        return np.column_stack([xy[:, 0] + cx, xy[:, 1] + cy, np.full(len(xy), z0 + z_rel)])

    hulls: list[np.ndarray] = []

    # 1. Floor plate convex hull (24 bottom + 24 top = 48 <= 64 verts), omitted for open-bottom frames.
    if has_floor:
        floor_hull = np.vstack([ring3_in(fz, n_c=6), ring3_in(z_floor_top, n_c=6)])
        hulls.append(cap_hull_vertices(floor_hull, max_verts=HULL_MAX_VERTS, z_floor=z0))

    # 2. Perimeter wall staves: 4 straight walls + 4 * corner_staves corner arcs.
    corners = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    segs: list[list[tuple[str, Any, float]]] = []
    for k, c in enumerate(corners):
        phis = np.linspace(0.0, np.pi / 2.0, corner_staves + 1)
        half = (np.pi / 4.0) / corner_staves
        for p0, p1 in zip(phis[:-1], phis[1:]):
            segs.append([("corner", (c, float(p0)), half), ("corner", (c, float(p1)), half)])
        nxt = corners[(k + 1) % 4]
        kind = "long" if k % 2 == 0 else "short"
        segs.append([("straight", (c, kind), 0.0), ("straight", (nxt, kind), 0.0)])

    def stave_pts(z_rel: float, is_inner: bool, seg: list[tuple[str, Any, float]]) -> np.ndarray:
        a, b, r = sec_in(z_rel) if is_inner else sec_out(z_rel)
        out = []
        for kind, val, half in seg:
            if kind == "corner":
                (sx, sy), phi = val
                # Push inner corner vertices radially outward by 1/cos(half) so the chord never enters cavity.
                rr = r / np.cos(half) if is_inner else r
                out.append((cx + sx * (a - r + rr * np.cos(phi)), cy + sy * (b - r + rr * np.sin(phi)), z0 + z_rel))
            else:
                (sx, sy), wall_kind = val
                if wall_kind == "long":
                    out.append((cx + sx * (a - r), cy + sy * b, z0 + z_rel))
                else:
                    out.append((cx + sx * a, cy + sy * (b - r), z0 + z_rel))
        return np.array(out, dtype=np.float64)

    # Split into 2 vertical bands if significant flare/lip exists, else 1 band from z=0 to z=h.
    z_bands = [(0.0, h)]
    if abs(a_top - a_bot) > 0.008 or abs(b_top - b_bot) > 0.008:
        z_mid = 0.5 * h
        z_bands = [(0.0, z_mid), (z_mid, h)]

    for seg in segs:
        for za, zb in z_bands:
            pts_stave = np.vstack(
                [
                    stave_pts(za, False, seg),
                    stave_pts(za, True, seg),
                    stave_pts(zb, False, seg),
                    stave_pts(zb, True, seg),
                ]
            )
            hulls.append(cap_hull_vertices(pts_stave, max_verts=HULL_MAX_VERTS, z_floor=z0))

    # 3. Extra non-body parts (e.g., grips seated in rim notches or protruding handles): 1 capped hull each.
    for ep in extra_parts or []:
        if len(ep.points) >= 4:
            hulls.append(cap_hull_vertices(ep.points, max_verts=HULL_MAX_VERTS, z_floor=z0))

    # 4. Dense cavity probe grid strictly inside inner walls above floor_top.
    probes_list = []
    for z_rel in np.linspace(z_floor_top + 0.001, h - 0.001, 16):
        ai, bi, ri = sec_in(float(z_rel), extra_inset=CAVITY_PROBE_MARGIN)
        if ai <= 0.002 or bi <= 0.002:
            continue
        ring = _rounded_rect_ring(ai, bi, ri, n_corner=8)
        xs = np.linspace(-ai * 0.85, ai * 0.85, 11)
        ys = np.linspace(-bi * 0.85, bi * 0.85, 9)
        gx, gy = np.meshgrid(xs, ys)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        dx = np.maximum(np.abs(grid[:, 0]) - (ai - ri), 0.0)
        dy = np.maximum(np.abs(grid[:, 1]) - (bi - ri), 0.0)
        grid = grid[dx * dx + dy * dy <= ri * ri]
        xy = np.vstack([grid, ring])
        probes_list.append(np.column_stack([xy[:, 0] + cx, xy[:, 1] + cy, np.full(len(xy), z0 + z_rel)]))
    probes = np.vstack(probes_list) if probes_list else np.zeros((0, 3), dtype=np.float64)
    return hulls, probes


def build_hollow_polar_hulls(
    model_pts: np.ndarray,
    extra_parts: list[PartMesh] | None = None,
    *,
    model_tris: np.ndarray | None = None,
    floor_thickness: float | None = None,
    wall_thickness: float | None = None,
    n_staves: int = 16,
    n_bands: int = 3,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Generate PhysX-safe base disk (when closed-bottom) + angular wall staves (+ fused handle hulls)
    for a hollow cylindrical/conical/tapered cup, bowl, mug, or open-bottom ring."""
    lo, hi = model_pts.min(axis=0), model_pts.max(axis=0)
    z0, z1 = float(lo[2]), float(hi[2])
    h = z1 - z0
    info = _analyze_hollow_mesh(model_pts, model_tris)
    cx = float(info["cx"]) if info.get("is_hollow") else float((lo[0] + hi[0]) / 2.0)
    cy = float(info["cy"]) if info.get("is_hollow") else float((lo[1] + hi[1]) / 2.0)
    p = model_pts - np.array([cx, cy, z0])
    r = np.hypot(p[:, 0], p[:, 1])

    # Determine whether this polar hollow object has a closed bottom floor or is an open-bottom ring/annulus.
    has_floor = bool(info.get("has_floor", True)) if floor_thickness is None else float(floor_thickness) > 0.0
    if floor_thickness is not None:
        tb = max(float(floor_thickness), FLAT_BOTTOM_TOL) if has_floor else 0.0
    elif has_floor:
        if model_tris is not None and len(model_tris) >= 4 and info.get("is_hollow"):
            tb = max(float(info["floor_top_rel"]), FLAT_BOTTOM_TOL)
        else:
            r_max_all = float(np.max(r))
            core = p[r < 0.25 * r_max_all]
            tb = float(np.clip(np.max(core[:, 2]), 0.003, 0.35 * h)) if len(core) > 0 else 0.007
            tb = max(tb, FLAT_BOTTOM_TOL)
    else:
        tb = 0.0

    # Sample outer and inner body radius profiles across Z bands using exact mesh cross-section rays
    # (completely immune to sparse B-rep vertices AND fused handles!).
    z_levels = np.linspace(tb, h, n_bands + 1)
    r_out_levels: list[float] = []
    r_in_levels: list[float] = []

    use_slices = model_tris is not None and len(model_tris) >= 4
    for k, zl in enumerate(z_levels):
        # Clamp slice height slightly inside (tb, h) so top/bottom caps don't graze the slice plane.
        z_probe = float(np.clip(zl, tb + 0.001, h - 0.001)) if h - tb > 0.003 else 0.5 * (tb + h)
        ro: float | None = None
        ri: float | None = None
        if use_slices and model_tris is not None:
            segs = _slice_mesh_segments_z(model_pts, model_tris, z0 + z_probe)
            r_in_s, r_out_s = _ray_sectors_from_center(segs, (cx, cy), n_sectors=36)
            valid_in = np.isfinite(r_in_s)
            valid_out = np.isfinite(r_out_s)
            if int(valid_in.sum()) >= 18 and int(valid_out.sum()) >= 18:
                # Median outer radius ignores fused handles/spouts occupying a few sectors!
                ro = float(np.nanmedian(r_out_s))
                if wall_thickness is not None:
                    ri = max(ro - float(wall_thickness), 0.002)
                else:
                    ri = float(np.nanpercentile(r_in_s, 10))
                    if ro - ri < 0.0015:
                        ri = max(ro - 0.003, 0.002)

        if ro is None or ri is None:
            dz = max(0.06 * h, 0.004)
            slab = r[np.abs(p[:, 2] - zl) <= dz]
            if len(slab) == 0:
                slab = r[r > 0.002] if np.any(r > 0.002) else r
            ro = float(np.percentile(slab, 90))
            if wall_thickness is not None:
                ri = max(ro - float(wall_thickness), 0.002)
            else:
                inner_cand = slab[slab > 0.35 * ro] if k == 0 else slab
                ri = float(np.min(inner_cand)) if len(inner_cand) > 0 else ro - 0.004
                if ro - ri < 0.002:
                    ri = max(ro - 0.004, 0.002)

        r_out_levels.append(ro)
        r_in_levels.append(ri)

    hulls: list[np.ndarray] = []

    # 1. Solid base disk from z=0 to z=tb (only when container has a floor!).
    if has_floor:
        bot_slab = r[p[:, 2] <= FLAT_BOTTOM_TOL]
        # Cap r_base by 1.05 * r_out_levels[0] so a low handle/foot can't blow up the base disk.
        r_base = float(np.max(bot_slab)) if len(bot_slab) > 0 else r_out_levels[0]
        r_base = min(r_base, r_out_levels[0] * 1.05)
        ang_base = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        base_bot = np.column_stack([cx + r_base * np.cos(ang_base), cy + r_base * np.sin(ang_base), np.full(24, z0)])
        base_top = np.column_stack(
            [cx + r_out_levels[0] * np.cos(ang_base), cy + r_out_levels[0] * np.sin(ang_base), np.full(24, z0 + tb)]
        )
        hulls.append(cap_hull_vertices(np.vstack([base_bot, base_top]), max_verts=HULL_MAX_VERTS, z_floor=z0))

    # 2. Angular wall staves between consecutive Z levels.
    # Push inner stave corners out by 1/cos(dtheta/2) so the chord stays tangent to r_in (no cavity intrusion).
    dtheta = 2.0 * np.pi / n_staves
    secant = 1.0 / np.cos(dtheta / 2.0)
    for b in range(n_bands):
        za, zb = float(z_levels[b]), float(z_levels[b + 1])
        ro0, ro1 = r_out_levels[b], r_out_levels[b + 1]
        ri0, ri1 = r_in_levels[b], r_in_levels[b + 1]
        ri0_eff = min(ri0 * secant, ro0 - 0.0005)
        ri1_eff = min(ri1 * secant, ro1 - 0.0005)
        for s in range(n_staves):
            a0 = s * dtheta
            a1 = (s + 1) * dtheta
            am = 0.5 * (a0 + a1)
            pts_s = np.array(
                [
                    (cx + ro0 * np.cos(a0), cy + ro0 * np.sin(a0), z0 + za),
                    (cx + ro0 * np.cos(am), cy + ro0 * np.sin(am), z0 + za),
                    (cx + ro0 * np.cos(a1), cy + ro0 * np.sin(a1), z0 + za),
                    (cx + ro1 * np.cos(a0), cy + ro1 * np.sin(a0), z0 + zb),
                    (cx + ro1 * np.cos(am), cy + ro1 * np.sin(am), z0 + zb),
                    (cx + ro1 * np.cos(a1), cy + ro1 * np.sin(a1), z0 + zb),
                    (cx + ri0_eff * np.cos(a0), cy + ri0_eff * np.sin(a0), z0 + za),
                    (cx + ri0_eff * np.cos(a1), cy + ri0_eff * np.sin(a1), z0 + za),
                    (cx + ri1_eff * np.cos(a0), cy + ri1_eff * np.sin(a0), z0 + zb),
                    (cx + ri1_eff * np.cos(a1), cy + ri1_eff * np.sin(a1), z0 + zb),
                ],
                dtype=np.float64,
            )
            hulls.append(cap_hull_vertices(pts_s, max_verts=HULL_MAX_VERTS, z_floor=z0))

    # 2b. Protruding fused features on `model` (e.g., handle unioned into a mug shell):
    # collect vertices strictly outside the circular body wall and emit up to 3 vertical-band convex hulls.
    r_body_at_p = np.interp(np.clip(p[:, 2], z_levels[0], z_levels[-1]), z_levels, r_out_levels)
    protruding = model_pts[r > r_body_at_p + 0.003]
    if len(protruding) >= 4:
        pz_lo, pz_hi = float(protruding[:, 2].min()), float(protruding[:, 2].max())
        if pz_hi - pz_lo > 0.015:
            bands = np.linspace(pz_lo, pz_hi, 4)
            band_ranges = list(zip(bands[:-1], bands[1:]))
        else:
            band_ranges = [(pz_lo, pz_hi)]
        emitted_protruding = 0
        for bz0, bz1 in band_ranges:
            seg_pts = protruding[(protruding[:, 2] >= bz0 - 1e-4) & (protruding[:, 2] <= bz1 + 1e-4)]
            if len(seg_pts) < 4:
                continue
            try:
                ch = ConvexHull(_unique_points(seg_pts))
                if ch.volume > 1e-10:
                    hulls.append(cap_hull_vertices(seg_pts, max_verts=HULL_MAX_VERTS, z_floor=z0))
                    emitted_protruding += 1
            except Exception:
                continue
        # Sparse B-rep handles may have vertices only at top/bottom so per-band subsets are coplanar;
        # fall back to a single capped convex hull over all protruding points.
        if emitted_protruding == 0:
            try:
                u_prot = _unique_points(protruding)
                if len(u_prot) >= 4 and ConvexHull(u_prot).volume > 1e-10:
                    hulls.append(cap_hull_vertices(u_prot, max_verts=HULL_MAX_VERTS, z_floor=z0))
            except Exception:
                pass

    # 3. Extra parts (e.g., separate handle, lid) as separate capped hulls.
    for ep in extra_parts or []:
        if len(ep.points) >= 4:
            hulls.append(cap_hull_vertices(ep.points, max_verts=HULL_MAX_VERTS, z_floor=z0))

    # 4. Dense cavity probe points strictly inside r_in(z) - CAVITY_PROBE_MARGIN.
    probes_list = []
    probe_ang = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    for z_rel in np.linspace(tb + 0.001, h - 0.001, 20):
        ri_z = float(np.interp(z_rel, z_levels, r_in_levels)) - CAVITY_PROBE_MARGIN
        if ri_z <= 0.001:
            continue
        for frac in (0.0, 0.4, 0.75, 0.98):
            if frac == 0.0:
                probes_list.append(np.array([[cx, cy, z0 + z_rel]]))
            else:
                rr = frac * ri_z
                probes_list.append(
                    np.column_stack([cx + rr * np.cos(probe_ang), cy + rr * np.sin(probe_ang), np.full(32, z0 + z_rel)])
                )
    probes = np.vstack(probes_list) if probes_list else np.zeros((0, 3), dtype=np.float64)
    return hulls, probes


def verify_hulls(
    hulls: list[np.ndarray],
    z_floor: float,
    cavity_probes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify every PhysX GPU collider invariant before authoring USD."""
    if not hulls:
        raise ValueError("No collision hulls generated")
    max_verts = 0
    for i, h in enumerate(hulls):
        uniq = _unique_points(h)
        if len(uniq) > HULL_MAX_VERTS:
            raise ValueError(f"hull_{i:02d} has {len(uniq)} vertices (> {HULL_MAX_VERTS} PhysX GPU limit)")
        max_verts = max(max_verts, len(uniq))
        dz = uniq[:, 2] - z_floor
        bad_plane = (dz > 1e-6) & (dz < FLAT_BOTTOM_TOL - 1e-9)
        if np.any(bad_plane):
            min_bad = float(np.min(dz[bad_plane]))
            raise ValueError(
                f"hull_{i:02d} has vertex {min_bad * 1000:.3f} mm above floor (within PhysX 1.5 mm plane tolerance)"
            )
        ch = ConvexHull(uniq)
        if ch.volume <= 1e-12:
            raise ValueError(f"hull_{i:02d} has degenerate volume {ch.volume}")
        if cavity_probes is not None and len(cavity_probes) > 0:
            eq = ch.equations  # (F, 4): n.x + d <= 0 inside
            inside = (cavity_probes @ eq[:, :3].T + eq[:, 3]).max(axis=1) < -1e-6
            if np.any(inside):
                pt = cavity_probes[inside][0]
                raise ValueError(f"hull_{i:02d} intrudes into hollow cavity at {pt.round(5).tolist()}")
    return {
        "num_hulls": len(hulls),
        "max_hull_verts": max_verts,
        "cavity_probes_checked": int(len(cavity_probes)) if cavity_probes is not None else 0,
    }


def _build_pruned_part_hulls(
    parts: dict[str, PartMesh],
    z_floor: float,
    *,
    min_collider_volume_cm3: float = 0.1,
    enclosure_tol_m: float = 0.0005,
) -> tuple[list[np.ndarray], list[str]]:
    """Build per-part convex hulls while pruning redundant enclosed inlays and micro decorative parts.

    Always keeps `"model"`. Any non-primary part whose capped hull is strictly contained within
    `enclosure_tol_m` of an already-kept larger structural hull contributes zero collision surface
    and is pruned. Tiny decorative parts below `min_collider_volume_cm3` are also pruned provided
    their removal does not shrink the overall collision bounding box by > 0.5 mm on any face.
    """
    candidates: list[tuple[str, np.ndarray, ConvexHull, float]] = []
    for k, pm in parts.items():
        hp = cap_hull_vertices(pm.points, max_verts=HULL_MAX_VERTS, z_floor=z_floor)
        ch = ConvexHull(_unique_points(hp))
        candidates.append((k, hp, ch, float(ch.volume) * 1e6))

    # Process primary "model" first, then remaining parts from largest to smallest volume.
    candidates.sort(key=lambda item: (0 if item[0] == "model" else 1, -item[3]))

    kept_hulls: list[np.ndarray] = []
    kept_eqs: list[np.ndarray] = []
    kept_names: list[str] = []
    pruned: list[str] = []

    all_lo = np.min(np.vstack([c[1] for c in candidates]), axis=0)
    all_hi = np.max(np.vstack([c[1] for c in candidates]), axis=0)

    for k, hp, ch, vol_cm3 in candidates:
        if k == "model":
            kept_hulls.append(hp)
            kept_eqs.append(ch.equations)
            kept_names.append(k)
            continue

        # 1. Prune parts already enclosed within an existing larger structural hull.
        enclosed = any(float(np.max(hp @ eq[:, :3].T + eq[:, 3])) <= enclosure_tol_m for eq in kept_eqs)
        if enclosed:
            pruned.append(k)
            continue

        # 2. Prune cosmetic micro-parts (< min_collider_volume_cm3) if they don't expand the outer bbox > 0.5 mm.
        if min_collider_volume_cm3 > 0.0 and vol_cm3 < min_collider_volume_cm3:
            cur_pts = np.vstack(kept_hulls)
            cur_lo, cur_hi = cur_pts.min(axis=0), cur_pts.max(axis=0)
            p_lo, p_hi = hp.min(axis=0), hp.max(axis=0)
            expands_outer = bool(
                np.any((p_lo < cur_lo - 0.0005) & (np.abs(p_lo - all_lo) < 0.001))
                or np.any((p_hi > cur_hi + 0.0005) & (np.abs(p_hi - all_hi) < 0.001))
            )
            if not expands_outer:
                pruned.append(k)
                continue

        kept_hulls.append(hp)
        kept_eqs.append(ch.equations)
        kept_names.append(k)

    return kept_hulls, pruned


def build_collision_hulls(
    parts: dict[str, PartMesh],
    *,
    mode: str = "auto",
    floor_z: float | None = None,
    floor_thickness: float | None = None,
    wall_thickness: float | None = None,
    corner_radius: float | None = None,
    min_collider_volume_cm3: float = 0.1,
) -> tuple[list[np.ndarray], str, dict[str, Any]]:
    """Build and verify PhysX-safe collision hulls for centered Z-up parts."""
    all_pts = np.vstack([p.points for p in parts.values()])
    z_floor = float(all_pts[:, 2].min())
    model = parts["model"]
    extras = [p for k, p in parts.items() if k != "model"]

    resolved_mode = mode
    if mode == "auto":
        is_hollow, is_polar, _ = _detect_hollow_profile(model.points, model.triangles)
        if not is_hollow:
            resolved_mode = "part_hulls" if len(parts) > 1 else "solid"
        elif is_polar:
            resolved_mode = "hollow_polar"
        else:
            resolved_mode = "hollow_rect"

    cavity_probes: np.ndarray | None = None
    pruned_parts: list[str] = []
    if resolved_mode == "solid":
        hulls = [cap_hull_vertices(all_pts, max_verts=HULL_MAX_VERTS, z_floor=z_floor)]
    elif resolved_mode == "part_hulls":
        hulls, pruned_parts = _build_pruned_part_hulls(
            parts, z_floor=z_floor, min_collider_volume_cm3=min_collider_volume_cm3
        )
    elif resolved_mode == "hollow_polar":
        hulls, cavity_probes = build_hollow_polar_hulls(
            model.points,
            extras,
            model_tris=model.triangles,
            floor_thickness=floor_thickness,
            wall_thickness=wall_thickness,
        )
    elif resolved_mode == "hollow_rect":
        hulls, cavity_probes = build_hollow_rect_hulls(
            model.points,
            extras,
            model_tris=model.triangles,
            floor_z=floor_z,
            floor_thickness=floor_thickness,
            wall_thickness=wall_thickness,
            corner_radius=corner_radius,
        )
    else:
        raise ValueError(f"Unknown collision mode: {mode!r}")

    stats = verify_hulls(hulls, z_floor=z_floor, cavity_probes=cavity_probes)
    if pruned_parts:
        stats["pruned_parts"] = pruned_parts
    return hulls, resolved_mode, stats


# ---------------------------------------------------------------- USD authoring
def _add_xform(stage: Usd.Stage, path: str) -> UsdGeom.Xform:
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    return xf


def _add_mesh(
    stage: Usd.Stage,
    path: str,
    pts: np.ndarray,
    tris: np.ndarray,
    normals: np.ndarray | None = None,
    normals_interp: str = "vertex",
    uv: np.ndarray | None = None,
    double_sided: bool = False,
) -> UsdGeom.Mesh:
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(tris.reshape(-1).astype(np.int32).tolist()))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))]))
    if normals is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        m.SetNormalsInterpolation(
            UsdGeom.Tokens.faceVarying if normals_interp == "faceVarying" else UsdGeom.Tokens.vertex
        )
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    if double_sided:
        m.CreateDoubleSidedAttr(True)
    return m


def _add_material(
    stage: Usd.Stage, path: str, mat_spec: MaterialSpec, texture_asset_path: str | None = None
) -> UsdShade.Material:
    """Author Isaac RTX MDL shader (OmniPBR / OmniSurface / OmniGlass) + UsdPreviewSurface fallback."""
    mdl = mat_spec.mdl_override
    if mdl is None:
        if mat_spec.transmission >= 0.6:
            mdl = "OmniGlass"
        elif mat_spec.transmission >= 0.1 or mat_spec.alpha < 0.95:
            mdl = "OmniSurface"
        else:
            mdl = "OmniPBR"

    rgb = Gf.Vec3f(*mat_spec.rgb)
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.SetSourceAsset(Sdf.AssetPath(f"{mdl}.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier(mdl, "mdl")

    if mdl == "OmniGlass":
        sh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(rgb)
        sh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.5)
        sh.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(float(mat_spec.roughness))
        sh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
        preview_opacity = max(0.15, 1.0 - mat_spec.transmission)
    elif mdl == "OmniSurface":
        trans_w = float(np.clip(max(mat_spec.transmission, 1.0 - mat_spec.alpha), 0.1, 0.95))
        sh.CreateInput("diffuse_reflection_weight", Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(rgb)
        if texture_asset_path:
            sh.CreateInput("diffuse_reflection_color_image", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(texture_asset_path)
            )
        sh.CreateInput("enable_specular_transmission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("specular_transmission_color", Sdf.ValueTypeNames.Color3f).Set(rgb)
        sh.CreateInput("specular_transmission_weight", Sdf.ValueTypeNames.Float).Set(trans_w)
        sh.CreateInput("specular_reflection_roughness", Sdf.ValueTypeNames.Float).Set(float(mat_spec.roughness))
        sh.CreateInput("specular_reflection_ior", Sdf.ValueTypeNames.Float).Set(1.49)
        sh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
        preview_opacity = max(0.25, 1.0 - 0.5 * trans_w)
    else:
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(rgb)
        if texture_asset_path:
            sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_asset_path))
            sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(rgb)
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(mat_spec.roughness))
        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(mat_spec.metallic))
        preview_opacity = float(mat_spec.alpha)

    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))

    pv = UsdShade.Shader.Define(stage, f"{path}/Preview")
    pv.CreateIdAttr("UsdPreviewSurface")
    if texture_asset_path:
        st_reader = UsdShade.Shader.Define(stage, f"{path}/STReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv_tex = UsdShade.Shader.Define(stage, f"{path}/DiffuseTexture")
        uv_tex.CreateIdAttr("UsdUVTexture")
        uv_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_asset_path))
        uv_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        uv_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        uv_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        uv_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        pv.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            uv_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
    else:
        pv.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
    pv.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(preview_opacity))
    pv.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(mat_spec.roughness))
    pv.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(mat_spec.metallic))
    pv.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    mat.CreateSurfaceOutput().ConnectToSource(pv.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def write_rigid_usdz(
    out_usdz: Path, parts: dict[str, PartMesh], hulls: list[np.ndarray], *, allow_open_mesh: bool = False
) -> None:
    """Write a OpenFlywheel Real2Sim Rigid `object.usdz` stage."""
    out_usdz = Path(out_usdz)
    out_usdz.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        usdc = Path(td) / "object.usdc"
        tex_dir = Path(td) / "textures"
        tex_files: list[tuple[Path, str]] = []
        stage = Usd.Stage.CreateNew(str(usdc))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = _add_xform(stage, "/root")
        stage.SetDefaultPrim(root.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())

        _add_xform(stage, "/root/visual")
        mat_cache: dict[str, UsdShade.Material] = {}
        for part_name, pm in parts.items():
            vol = signed_volume(pm.points, pm.triangles)
            tris = pm.triangles
            flipped_winding = False
            if vol < 0:
                tris = tris[:, [0, 2, 1]]
                vol = -vol
                flipped_winding = True
            if vol <= 0 and not allow_open_mesh:
                raise ValueError(f"Visual part {part_name!r} has non-positive signed volume ({vol})")

            if pm.normals is not None:
                nrms = pm.normals
                if flipped_winding:
                    # Flip vertex normals if they oppose the corrected outward face normals.
                    fn = np.cross(
                        pm.points[tris[:, 1]] - pm.points[tris[:, 0]],
                        pm.points[tris[:, 2]] - pm.points[tris[:, 0]],
                    )
                    v_dot = np.einsum("ij,ij->i", nrms[tris[:, 0]] + nrms[tris[:, 1]] + nrms[tris[:, 2]], fn)
                    if float(np.sum(v_dot)) < 0.0:
                        nrms = -nrms
                mesh = _add_mesh(
                    stage,
                    f"/root/visual/{part_name}",
                    pm.points,
                    tris,
                    normals=nrms,
                    normals_interp="vertex",
                    uv=pm.uv,
                    double_sided=pm.material.double_sided,
                )
            else:
                cn = crease_normals(pm.points, tris)
                mesh = _add_mesh(
                    stage,
                    f"/root/visual/{part_name}",
                    pm.points,
                    tris,
                    normals=cn,
                    normals_interp="faceVarying",
                    uv=pm.uv,
                    double_sided=pm.material.double_sided,
                )

            mat_key = pm.material.name
            if mat_key not in mat_cache:
                tex_rel: str | None = None
                if pm.material.base_color_texture is not None:
                    tex_dir.mkdir(parents=True, exist_ok=True)
                    ext = pm.material.base_color_ext or "png"
                    tex_name = f"{mat_key}.{ext}"
                    tex_file = tex_dir / tex_name
                    tex_file.write_bytes(pm.material.base_color_texture)
                    tex_rel = f"./textures/{tex_name}"
                    tex_files.append((tex_file, f"textures/{tex_name}"))
                mat_cache[mat_key] = _add_material(
                    stage, f"/root/_materials/{mat_key}", pm.material, texture_asset_path=tex_rel
                )
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat_cache[mat_key])

        _add_xform(stage, "/root/collision")
        for i, h in enumerate(hulls):
            uniq = _unique_points(h)
            ch = ConvexHull(uniq)
            tri = ch.simplices.copy()
            n = np.cross(uniq[tri[:, 1]] - uniq[tri[:, 0]], uniq[tri[:, 2]] - uniq[tri[:, 0]])
            flip = np.einsum("ij,ij->i", n, ch.equations[:, :3]) < 0
            tri[flip] = tri[flip][:, ::-1]
            used, tri_remapped = np.unique(tri, return_inverse=True)
            cm = _add_mesh(stage, f"/root/collision/hull_{i:02d}", uniq[used], tri_remapped.reshape(-1, 3))
            prim = cm.GetPrim()
            cm.CreatePurposeAttr(UsdGeom.Tokens.guide)
            vis = UsdGeom.VisibilityAPI.Apply(prim)
            vis.CreateRenderVisibilityAttr(UsdGeom.Tokens.invisible)
            vis.CreateGuideVisibilityAttr(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)

        stage.Save()
        zip_writer = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
        zw = zip_writer.CreateNew(str(out_usdz))
        zw.AddFile(str(usdc), "object.usdc")
        for src_path, rel_path in tex_files:
            zw.AddFile(str(src_path), rel_path)
        zw.Save()


# ---------------------------------------------------------------- spec.json & metadata / description
def _r4(vals: Any) -> list[float]:
    return [round(float(v), 4) for v in vals]


def parse_spec_dimensions_mm(raw: Any) -> dict[str, float]:
    """Parse `spec.json` `dimensions_mm` whether stored as a dict or Chinese/English prose string."""
    if isinstance(raw, dict):
        out: dict[str, float] = {}
        for k, v in raw.items():
            if isinstance(v, int | float):
                out[str(k)] = float(v)
            elif isinstance(v, str):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(cm|mm|m)?", v, re.I)
                if m:
                    val = float(m.group(1))
                    unit = (m.group(2) or "mm").lower()
                    out[str(k)] = val * (10.0 if unit == "cm" else 1000.0 if unit == "m" else 1.0)
        return out
    if isinstance(raw, str):
        out = {}
        for seg in re.split(r"[，,；;\n]+", raw):
            seg = seg.strip()
            if not seg:
                continue
            m = re.match(r"^([^\d:：]+?)[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*(cm|mm|m)?", seg, re.I)
            if m:
                key = m.group(1).strip()
                val = float(m.group(2))
                unit = (m.group(3) or "mm").lower()
                out[key] = round(val * (10.0 if unit == "cm" else 1000.0 if unit == "m" else 1.0), 3)
        return out
    return {}


def compute_measurements_mm(
    parts: dict[str, PartMesh],
    spec_dims: dict[str, float],
    measure_map: dict[str, str] | None = None,
) -> dict[str, float]:
    """Measure centered mesh dimensions in mm matching `spec.json` keys.

    measure_map values can be: `model_x`, `model_y`, `model_z`, `all_x`, `all_y`, `all_z`,
    `bottom_x`, `bottom_y`, `bottom_d`, `top_d`, `inner_d`, `<part_name>_(x|y|z)` (when not
    colliding with a built-in rule), or explicit `part:<part_name>_(x|y|z)`.
    """
    model_part = parts["model"]
    model_pts = model_part.points
    all_pts = np.vstack([p.points for p in parts.values()])
    model_ext = np.ptp(model_pts, axis=0) * 1000.0
    all_ext = np.ptp(all_pts, axis=0) * 1000.0

    z_lo = float(model_pts[:, 2].min())
    z_hi = float(model_pts[:, 2].max())
    h = z_hi - z_lo
    # Bottom ring: just above bottom fillet (between 3% and 6% of height, or z_lo + 3 mm)
    foot_band = model_pts[
        (model_pts[:, 2] >= z_lo + min(0.0025, 0.03 * h)) & (model_pts[:, 2] <= z_lo + min(0.006, 0.08 * h))
    ]
    if len(foot_band) < 4:
        foot_band = model_pts[model_pts[:, 2] <= z_lo + 0.05 * h]
    top_band = model_pts[model_pts[:, 2] >= z_hi - min(0.005, 0.08 * h)]

    # Inner diameter (if hollow cavity exists) from exact mid-height mesh slice.
    inner_d_mm: float | None = None
    hollow_info = _analyze_hollow_mesh(model_pts, model_part.triangles)
    if hollow_info.get("is_hollow") and float(hollow_info.get("r_in_med", 0.0)) > 0.0:
        inner_d_mm = float(hollow_info["r_in_med"]) * 2000.0

    table: dict[str, float] = {
        "model_x": float(model_ext[0]),
        "model_y": float(model_ext[1]),
        "model_z": float(model_ext[2]),
        "all_x": float(all_ext[0]),
        "all_y": float(all_ext[1]),
        "all_z": float(all_ext[2]),
        "bottom_x": float(np.ptp(foot_band[:, 0]) * 1000.0) if len(foot_band) else float(model_ext[0]),
        "bottom_y": float(np.ptp(foot_band[:, 1]) * 1000.0) if len(foot_band) else float(model_ext[1]),
        "bottom_d": float(max(np.ptp(foot_band[:, 0]), np.ptp(foot_band[:, 1])) * 1000.0)
        if len(foot_band)
        else float(model_ext[0]),
        "top_d": float(max(np.ptp(top_band[:, 0]), np.ptp(top_band[:, 1])) * 1000.0)
        if len(top_band)
        else float(model_ext[0]),
        "inner_d": inner_d_mm if inner_d_mm is not None else float(min(model_ext[0], model_ext[1])),
    }
    for pname, pmesh in parts.items():
        pext = np.ptp(pmesh.points, axis=0) * 1000.0
        for axis_i, axis_lbl in enumerate(("x", "y", "z")):
            val = float(pext[axis_i])
            table[f"part:{pname}_{axis_lbl}"] = val
            table.setdefault(f"{pname}_{axis_lbl}", val)

    def eval_rule(rule: str) -> float:
        if rule not in table:
            raise ValueError(f"Unknown measurement rule {rule!r}; valid: {sorted(table)}")
        return round(table[rule], 1)

    if measure_map:
        return {k: eval_rule(rule) for k, rule in measure_map.items()}

    if not spec_dims:
        return {
            "x_mm": round(float(model_ext[0]), 1),
            "y_mm": round(float(model_ext[1]), 1),
            "z_mm": round(float(model_ext[2]), 1),
        }

    out: dict[str, float] = {}
    for key in spec_dims:
        kl = key.lower().strip()
        if any(tok in kl for tok in ("内径", "内边", "inner_d", "inner_diameter", "bore")) or re.search(r"\bid\b", kl):
            out[key] = eval_rule("inner_d")
        elif any(tok in kl for tok in ("高", "height")) or re.search(r"\bh\b", kl):
            out[key] = eval_rule("model_z")
        elif any(tok in kl for tok in ("底", "base", "bottom")):
            out[key] = eval_rule("bottom_d")
        elif any(tok in kl for tok in ("含把手", "total_length", "overall_length")):
            out[key] = round(float(max(all_ext[0], all_ext[1])), 1)
        elif any(tok in kl for tok in ("口", "外径", "直径", "rim", "diameter")) or re.search(r"\bod\b", kl):
            out[key] = eval_rule("top_d")
        elif any(tok in kl for tok in ("长", "length")) or re.search(r"\bl\b", kl):
            out[key] = round(float(max(model_ext[0], model_ext[1])), 1)
        elif any(tok in kl for tok in ("宽", "width")) or re.search(r"\bw\b", kl):
            out[key] = round(float(min(model_ext[0], model_ext[1])), 1)
        else:
            out[key] = eval_rule("model_x")
    return out


def check_measurements_tolerance(actual: dict[str, float], target: dict[str, float]) -> list[str]:
    """Check OpenFlywheel tolerance: |actual - target| <= max(2.0 mm, 2% of target)."""
    errors: list[str] = []
    for k, want in target.items():
        if k not in actual:
            errors.append(f"missing measurement key {k!r} (spec expects {want} mm)")
            continue
        got = actual[k]
        tol = max(2.0, 0.02 * abs(want))
        if abs(got - want) > tol + 1e-6:
            errors.append(f"{k}: got {got:.1f} mm vs spec {want:.1f} mm (diff {got - want:+.1f} mm > tol {tol:.1f} mm)")
    return errors


def build_metadata(
    uid: str,
    parts: dict[str, PartMesh],
    mass_kg: float,
    measurements_mm: dict[str, float],
    *,
    variant_of: str | None = None,
    color_parts: list[str] | None = None,
    static_friction: float | None = None,
    dynamic_friction: float | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate OpenFlywheel Rigid `metadata.json` matching `make_plastic_cups.metadata()`."""
    all_pts = np.vstack([p.points for p in parts.values()])
    lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
    ext = hi - lo
    corners = [_r4((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    bbox = {"vertices": corners, "extents": _r4(ext)}

    # Contact circle radius from bottom vertices.
    bot_pts = all_pts[all_pts[:, 2] <= lo[2] + FLAT_BOTTOM_TOL]
    contact_r = float(np.min(np.ptp(bot_pts[:, :2], axis=0)) / 2.0) if len(bot_pts) >= 3 else float(min(ext[:2]) / 2.0)
    contact_r = max(contact_r, 0.005)
    n_faces = int(sum(len(p.triangles) for p in parts.values()))

    physics: dict[str, Any] = {"mass": round(float(mass_kg), 4), "size": _r4(ext)}
    if static_friction is not None:
        physics["static_friction"] = float(static_friction)
    if dynamic_friction is not None:
        physics["dynamic_friction"] = float(dynamic_friction)

    meta: dict[str, Any] = {
        "uuid": uid,
        "physics": physics,
        "geometry": {
            "faces": n_faces,
            "vertices": int(len(all_pts)),
            "aligned_bbox": bbox,
            "oriented_bbox": bbox,
            "radius": round(float(np.linalg.norm(all_pts, axis=1).max()), 4),
            "bbox": _r4(ext),
            "center": _r4((lo + hi) / 2.0),
        },
        "active": {
            "place": {
                "up": {
                    "orientation": [1.0, 0.0, 0.0, 0.0],
                    "projection_circle": {
                        "center": _r4((0.0, 0.0, lo[2], 1.0, 0.0, 0.0, 0.0)),
                        "radius": round(float(max(ext[:2]) / 2.0), 4),
                    },
                    "contact_circle": {
                        "center": _r4((0.0, 0.0, lo[2], 1.0, 0.0, 0.0, 0.0)),
                        "radius": round(contact_r, 4),
                    },
                }
            },
            "functional": {},
        },
        "passive": {"functional": {}, "support": {}},
        "measurements_mm": measurements_mm,
    }
    if color_parts:
        meta["visual"] = {"color_parts": list(color_parts)}
    if variant_of:
        meta["variant_of"] = variant_of
    if provenance:
        meta["sculta_provenance"] = provenance
    return meta


def build_description(uid: str, category: str, ext_m: np.ndarray, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate baseline `description.json` (canonical `names` are injected via `object_names.py apply`)."""
    spec = spec or {}
    name_en = spec.get("name_en") or category.replace("_", " ")
    color = spec.get("color") or "neutral"
    material = spec.get("material") or "rigid"
    cm = [round(float(v) * 100.0, 1) for v in ext_m]
    return {
        "uuid": uid,
        "caption": {
            "color": [str(color)],
            "material": [str(material)],
            "size": [f"about {cm[0]} x {cm[1]} x {cm[2]} cm"],
            "name": [str(name_en)],
            "shape": [f"{name_en} generated from Sculta B-Rep"],
            "function": ["manipulation and placement"],
        },
        "description": [
            f"{color} {material} {name_en} ({cm[0]} x {cm[1]} x {cm[2]} cm)",
            f"Real2Sim rigid {name_en} built via Sculta-to-USD bridge",
        ],
    }


# ---------------------------------------------------------------- Deep disk round-trip validator
def validate_rigid_asset(
    asset_dir: Path, *, spec_path: Path | None = None, allow_open_mesh: bool = False
) -> dict[str, Any]:
    """Validate a written `<category>/<index>/` asset directory against OpenFlywheel & check_object.py rules."""
    asset_dir = Path(asset_dir)
    usdz = asset_dir / "object.usdz"
    meta_path = asset_dir / "metadata.json"
    desc_path = asset_dir / "description.json"
    errors: list[str] = []
    warnings: list[str] = []

    for req in (usdz, meta_path, desc_path):
        if not req.is_file():
            errors.append(f"Missing required file: {req.name}")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    desc = json.loads(desc_path.read_text(encoding="utf-8"))
    stage = Usd.Stage.Open(str(usdz))
    if stage is None:
        return {"ok": False, "errors": [f"Failed to open USDZ stage: {usdz}"], "warnings": warnings}

    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        errors.append(f"Stage upAxis is {UsdGeom.GetStageUpAxis(stage)}, want Z")
    if abs(float(UsdGeom.GetStageMetersPerUnit(stage)) - 1.0) > 1e-6:
        errors.append(f"Stage metersPerUnit is {UsdGeom.GetStageMetersPerUnit(stage)}, want 1.0")
    default_prim = stage.GetDefaultPrim()
    if not default_prim.IsValid() or str(default_prim.GetPath()) != "/root":
        errors.append(f"defaultPrim is {default_prim.GetPath() if default_prim.IsValid() else None}, want /root")
    elif not default_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        errors.append("/root missing UsdPhysics.RigidBodyAPI")

    visual_meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
    collider_meshes: list[tuple[str, np.ndarray, list[int]]] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path_str = str(prim.GetPath())
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)

        if path_str.startswith("/root/visual/"):
            mat_bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if not mat_bound:
                errors.append(f"Visual mesh {path_str} has no bound material")
            if counts and all(c == 3 for c in counts):
                tris = indices.reshape(-1, 3)
                if not allow_open_mesh and signed_volume(pts, tris) <= 0:
                    errors.append(f"Visual mesh {path_str} has non-positive signed volume")
                visual_meshes.append((path_str, pts, tris))
            else:
                visual_meshes.append((path_str, pts, np.zeros((0, 3), dtype=np.int64)))
        elif path_str.startswith("/root/collision/"):
            if UsdGeom.Imageable(prim).GetPurposeAttr().Get() != UsdGeom.Tokens.guide:
                errors.append(f"Collider {path_str} purpose is not guide")
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                errors.append(f"Collider {path_str} missing UsdPhysics.CollisionAPI")
            approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approx != UsdPhysics.Tokens.convexHull and str(approx) != "convexHull":
                errors.append(f"Collider {path_str} approximation is {approx!r}, want 'convexHull'")
            uniq = _unique_points(pts)
            if len(uniq) > HULL_MAX_VERTS:
                errors.append(f"Collider {path_str} has {len(uniq)} vertices (> {HULL_MAX_VERTS})")
            if counts and max(counts) > FACE_MAX_VERTS:
                errors.append(f"Collider {path_str} has face with {max(counts)} verts (> {FACE_MAX_VERTS})")
            collider_meshes.append((path_str, uniq, counts))

    if not visual_meshes:
        errors.append("No visual meshes under /root/visual/")
    elif visual_meshes[0][0] != "/root/visual/model":
        errors.append(f"First visual mesh is {visual_meshes[0][0]}, want /root/visual/model")

    if not collider_meshes:
        errors.append("No collision hulls under /root/collision/")

    # Verify every relative texture path authored on shaders exists inside the USDZ archive.
    if usdz.suffix.lower() == ".usdz":
        with zipfile.ZipFile(usdz, "r") as zf:
            usdz_members = {m.lstrip("./") for m in zf.namelist()}
        for prim in stage.Traverse():
            if not prim.IsA(UsdShade.Shader):
                continue
            for attr_name in ("inputs:diffuse_texture", "inputs:diffuse_reflection_color_image", "inputs:file"):
                attr = prim.GetAttribute(attr_name)
                if not attr or not attr.IsValid():
                    continue
                val = attr.Get()
                if isinstance(val, Sdf.AssetPath) and val.path:
                    rel = val.path.lstrip("./")
                    if not rel.endswith(".mdl") and rel not in usdz_members:
                        errors.append(f"Shader {prim.GetPath()} references missing USDZ texture: {val.path!r}")

    # Centering, flat-bottom plane tolerance & static tipping stability checks.
    stability_margin_mm = None
    if visual_meshes and collider_meshes:
        all_vis = np.vstack([pts for _, pts, _ in visual_meshes])
        vis_lo, vis_hi = all_vis.min(axis=0), all_vis.max(axis=0)
        vis_ext = vis_hi - vis_lo
        vis_center = (vis_lo + vis_hi) / 2.0
        if np.max(np.abs(vis_center)) > 1e-4:
            errors.append(f"Visual mesh not centered at origin: center={vis_center.round(5).tolist()}")

        meta_size = np.array(meta["physics"]["size"], dtype=np.float64)
        if np.max(np.abs(meta_size - vis_ext)) > 0.0005:
            errors.append(f"metadata physics.size {meta_size.tolist()} != USD bbox {vis_ext.round(4).tolist()}")

        all_col = np.vstack([pts for _, pts, _ in collider_meshes])
        col_lo, col_hi = all_col.min(axis=0), all_col.max(axis=0)
        col_z_min = float(col_lo[2])
        if abs(col_z_min - vis_lo[2]) > 0.002:
            warnings.append(f"Collider bottom z={col_z_min:.4f} differs from visual bottom z={vis_lo[2]:.4f} (> 2 mm)")
        over_tol = np.maximum(0.005, 0.05 * vis_ext)
        under_tol = np.maximum(0.008, 0.08 * vis_ext)
        if np.any((vis_lo - col_lo) > over_tol) or np.any((col_hi - vis_hi) > over_tol):
            errors.append(
                f"Collider bbox {col_lo.round(4).tolist()}..{col_hi.round(4).tolist()} "
                f"protrudes beyond visual bbox {vis_lo.round(4).tolist()}..{vis_hi.round(4).tolist()}"
            )
        if np.any((col_lo - vis_lo) > under_tol) or np.any((vis_hi - col_hi) > under_tol):
            errors.append(
                f"Collider bbox {col_lo.round(4).tolist()}..{col_hi.round(4).tolist()} "
                f"misses visual bbox {vis_lo.round(4).tolist()}..{vis_hi.round(4).tolist()}"
            )
        for path_str, uniq, _ in collider_meshes:
            dz = uniq[:, 2] - col_z_min
            bad = (dz > 1e-6) & (dz < FLAT_BOTTOM_TOL - 1e-9)
            if np.any(bad):
                errors.append(f"Collider {path_str} violates PhysX 1.5 mm flat-bottom plane tolerance")

        # Predict static upright stability: volume-weighted XY center of mass must sit inside 2D bottom support hull.
        bot_support = all_col[np.abs(all_col[:, 2] - col_z_min) <= 1e-5][:, :2]
        if len(bot_support) >= 3:
            try:
                sup_hull = ConvexHull(bot_support)
                vol_total = 0.0
                com_acc = np.zeros(3, dtype=np.float64)
                for _, vpts, vtris in visual_meshes:
                    if len(vtris) > 0:
                        t0, t1, t2 = vpts[vtris[:, 0]], vpts[vtris[:, 1]], vpts[vtris[:, 2]]
                        tv = np.einsum("ij,ij->i", t0, np.cross(t1, t2)) / 6.0
                        sv = float(tv.sum())
                        if sv > 0:
                            vol_total += sv
                            com_acc += (tv[:, None] * (t0 + t1 + t2) / 4.0).sum(axis=0)
                com_xy = (com_acc / vol_total)[:2] if vol_total > 1e-12 else all_vis.mean(axis=0)[:2]
                signed_dists = -(sup_hull.equations[:, :2] @ com_xy + sup_hull.equations[:, 2])
                stability_margin_mm = round(float(np.min(signed_dists)) * 1000.0, 2)
                if stability_margin_mm <= 0.0:
                    errors.append(
                        f"CoM XY {com_xy.round(4).tolist()} falls outside bottom support polygon "
                        f"(margin {stability_margin_mm} mm)"
                    )
            except Exception as exc:
                warnings.append(f"Could not compute 2D support polygon: {exc}")
        else:
            errors.append(f"Too few bottom contact vertices ({len(bot_support)}) for stable standing")

    mass_kg = float((meta.get("physics") or {}).get("mass") or 0.0)
    if mass_kg <= 0.0:
        errors.append(f"Invalid physics.mass: {mass_kg}")
    elif mass_kg > MAX_RUNTIME_MASS_KG:
        warnings.append(f"physics.mass={mass_kg} kg exceeds runtime clamp ({MAX_RUNTIME_MASS_KG} kg)")

    if spec_path is not None and Path(spec_path).is_file():
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        spec_dims = parse_spec_dimensions_mm(spec.get("dimensions_mm"))
        if spec_dims:
            errors.extend(check_measurements_tolerance(meta.get("measurements_mm") or {}, spec_dims))
        if spec.get("mass_g"):
            want_mass = float(spec["mass_g"]) / 1000.0
            if abs(mass_kg - want_mass) > 0.005:
                warnings.append(f"mass_kg={mass_kg} differs from spec mass_g={spec['mass_g']}")

    if "names" not in desc:
        warnings.append(
            "description.json has no 'names' yet (run `python scripts/objects/object_names.py apply <root>`)"
        )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "visual_parts": [p for p, _, _ in visual_meshes],
        "num_colliders": len(collider_meshes),
        "max_collider_verts": max((len(u) for _, u, _ in collider_meshes), default=0),
        "stability_margin_mm": stability_margin_mm,
        "measurements_mm": meta.get("measurements_mm") or {},
        "size_m": (meta.get("physics") or {}).get("size"),
        "mass_kg": mass_kg,
    }


def _transform_parts(
    parts: dict[str, PartMesh],
    *,
    target_size_mm: tuple[float, float, float] | float | None = None,
    yaw_deg: float = 0.0,
) -> dict[str, PartMesh]:
    """Optionally rotate around Z, scale to target bbox size (mm), and center at bbox origin."""
    work = parts
    if abs(float(yaw_deg)) > 1e-6:
        rad = float(np.radians(yaw_deg))
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        work = {
            k: PartMesh(
                name=p.name,
                points=p.points @ rz.T,
                triangles=p.triangles,
                normals=(p.normals @ rz.T) if p.normals is not None else None,
                uv=p.uv,
                material=p.material,
            )
            for k, p in work.items()
        }

    every = np.vstack([p.points for p in work.values()])
    lo, hi = every.min(axis=0), every.max(axis=0)
    center = 0.5 * (lo + hi)
    ext = np.maximum(hi - lo, 1e-9)

    scale_vec = np.ones(3, dtype=np.float64)
    if target_size_mm is not None:
        if isinstance(target_size_mm, int | float):
            tgt = float(target_size_mm) / 1000.0
            if tgt <= 0:
                raise ValueError(f"target_size_mm must be positive, got {target_size_mm}")
            scale_vec[:] = tgt / float(ext.max())
        else:
            tgt_m = np.asarray(target_size_mm, dtype=np.float64) / 1000.0
            if tgt_m.shape != (3,) or np.any(tgt_m <= 0):
                raise ValueError(f"target_size_mm must be 3 positive numbers, got {target_size_mm!r}")
            scale_vec = tgt_m / ext

    inv_scale = 1.0 / scale_vec
    out: dict[str, PartMesh] = {}
    for k, p in work.items():
        pts = (p.points - center) * scale_vec
        nrm = p.normals
        if nrm is not None and not np.allclose(scale_vec, scale_vec[0]):
            nrm = nrm * inv_scale
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        out[k] = PartMesh(
            name=p.name,
            points=pts,
            triangles=p.triangles,
            normals=nrm,
            uv=p.uv,
            material=p.material,
        )
    return out


def _finalize_rigid_asset(
    parts: dict[str, PartMesh],
    out_root: Path,
    *,
    category: str,
    index: int,
    spec: dict[str, Any],
    spec_path: Path | None,
    mass_kg: float | None,
    collision_mode: str,
    floor_z: float | None,
    floor_thickness: float | None,
    wall_thickness: float | None,
    corner_radius: float | None,
    min_collider_volume_cm3: float,
    measure_map: dict[str, str] | None,
    color_parts: list[str] | None,
    variant_of: str | None,
    provenance: dict[str, Any],
    target_size_mm: tuple[float, float, float] | float | None = None,
    yaw_deg: float = 0.0,
    allow_open_mesh: bool = False,
) -> tuple[Path, dict[str, Any]]:
    centered = _transform_parts(parts, target_size_mm=target_size_mm, yaw_deg=yaw_deg)

    hulls, resolved_mode, hull_stats = build_collision_hulls(
        centered,
        mode=collision_mode,
        floor_z=floor_z,
        floor_thickness=floor_thickness,
        wall_thickness=wall_thickness,
        corner_radius=corner_radius,
        min_collider_volume_cm3=min_collider_volume_cm3,
    )

    spec_dims = parse_spec_dimensions_mm(spec.get("dimensions_mm"))
    measurements_mm = compute_measurements_mm(centered, spec_dims, measure_map=measure_map)
    if spec_dims:
        dim_errs = check_measurements_tolerance(measurements_mm, spec_dims)
        if dim_errs:
            raise ValueError("Dimension mismatch against spec.json: " + "; ".join(dim_errs))

    if mass_kg is None:
        mass_kg = float(spec["mass_g"]) / 1000.0 if spec.get("mass_g") else 0.15

    asset_dir = Path(out_root) / category / f"{index:05d}"
    asset_dir.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"bzf/rigid/{category}/{index}"))

    write_rigid_usdz(asset_dir / "object.usdz", centered, hulls, allow_open_mesh=allow_open_mesh)

    if color_parts is None and (spec.get("generalization") or {}).get("rt_color"):
        color_parts = ["model"]

    full_prov = {**provenance, "collision_mode": resolved_mode, "hull_stats": hull_stats}
    meta = build_metadata(
        uid,
        centered,
        mass_kg,
        measurements_mm,
        variant_of=variant_of,
        color_parts=color_parts,
        provenance=full_prov,
    )
    (asset_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")

    ext_m = np.ptp(np.vstack([p.points for p in centered.values()]), axis=0)
    desc = build_description(uid, category, ext_m, spec=spec)
    (asset_dir / "description.json").write_text(json.dumps(desc, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")

    validation = validate_rigid_asset(asset_dir, spec_path=spec_path, allow_open_mesh=allow_open_mesh)
    if not validation["ok"]:
        raise RuntimeError("Post-write USD validation failed: " + "; ".join(validation["errors"]))
    return asset_dir, {"meta": meta, "validation": validation, "sculta": full_prov}


def build_asset_from_glb(
    glb_path: Path,
    out_root: Path,
    *,
    category: str,
    index: int = 0,
    spec_path: Path | None = None,
    mass_kg: float | None = None,
    collision_mode: str = "auto",
    primary_part: str | None = None,
    floor_z: float | None = None,
    floor_thickness: float | None = None,
    wall_thickness: float | None = None,
    corner_radius: float | None = None,
    min_collider_volume_cm3: float = 0.1,
    measure_map: dict[str, str] | None = None,
    color_parts: list[str] | None = None,
    variant_of: str | None = None,
    target_size_mm: tuple[float, float, float] | float | None = None,
    yaw_deg: float = 0.0,
    allow_open_mesh: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Convert an existing `.glb`/`.gltf` (e.g. TRELLIS / Hunyuan3D / CAD export) into a validated Rigid USD asset."""
    glb_path = Path(glb_path)
    if not glb_path.is_file():
        raise FileNotFoundError(f"GLB/glTF file not found: {glb_path}")
    spec: dict[str, Any] = {}
    if spec_path is not None and Path(spec_path).is_file():
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    parts = load_glb(glb_path, primary_part=primary_part)
    provenance = {
        "source_glb": str(glb_path),
        "pipeline": "glb_direct",
        "textured_parts": [k for k, p in parts.items() if p.material.base_color_texture is not None],
    }
    return _finalize_rigid_asset(
        parts,
        out_root,
        category=category,
        index=index,
        spec=spec,
        spec_path=spec_path,
        mass_kg=mass_kg,
        collision_mode=collision_mode,
        floor_z=floor_z,
        floor_thickness=floor_thickness,
        wall_thickness=wall_thickness,
        corner_radius=corner_radius,
        min_collider_volume_cm3=min_collider_volume_cm3,
        measure_map=measure_map,
        color_parts=color_parts,
        variant_of=variant_of,
        provenance=provenance,
        target_size_mm=target_size_mm,
        yaw_deg=yaw_deg,
        allow_open_mesh=allow_open_mesh,
    )


# ---------------------------------------------------------------- End-to-end build function
def build_asset_from_sculta(
    script_path: Path,
    out_root: Path,
    *,
    category: str,
    index: int = 0,
    spec_path: Path | None = None,
    mass_kg: float | None = None,
    collision_mode: str = "auto",
    primary_part: str | None = None,
    floor_z: float | None = None,
    floor_thickness: float | None = None,
    wall_thickness: float | None = None,
    corner_radius: float | None = None,
    min_collider_volume_cm3: float = 0.1,
    measure_map: dict[str, str] | None = None,
    color_parts: list[str] | None = None,
    variant_of: str | None = None,
    sculta_bin: str | list[str] | None = None,
    unit: str | None = None,
    strict: bool = True,
    critique: bool = True,
    fail_on_critique: bool = False,
    render_preview: Path | None = None,
    draw_svg: Path | None = None,
    keep_glb: Path | None = None,
    target_size_mm: tuple[float, float, float] | float | None = None,
    yaw_deg: float = 0.0,
) -> tuple[Path, dict[str, Any]]:
    """Compile a `.sculta` script and write a validated OpenFlywheel Rigid asset directory."""
    spec: dict[str, Any] = {}
    if spec_path is not None and Path(spec_path).is_file():
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        glb_path = Path(keep_glb) if keep_glb is not None else Path(td) / "sculta_out.glb"
        sc_run = run_sculta(
            script_path,
            glb_path,
            sculta_bin=sculta_bin,
            unit=unit,
            strict=strict,
            critique=critique,
            fail_on_critique=fail_on_critique,
            render_png=render_preview,
            draw_svg=draw_svg,
        )
        parts = load_glb(glb_path, primary_part=primary_part)

    provenance = {
        "source_script": str(Path(script_path)),
        "sculta_elapsed_ms": sc_run.elapsed_ms,
        "sculta_findings": sc_run.findings,
        "sculta_contacts": sc_run.contacts,
    }
    return _finalize_rigid_asset(
        parts,
        out_root,
        category=category,
        index=index,
        spec=spec,
        spec_path=spec_path,
        mass_kg=mass_kg,
        collision_mode=collision_mode,
        floor_z=floor_z,
        floor_thickness=floor_thickness,
        wall_thickness=wall_thickness,
        corner_radius=corner_radius,
        min_collider_volume_cm3=min_collider_volume_cm3,
        measure_map=measure_map,
        color_parts=color_parts,
        variant_of=variant_of,
        provenance=provenance,
        target_size_mm=target_size_mm,
        yaw_deg=yaw_deg,
    )


def _parse_target_size_mm(raw: str | None) -> tuple[float, float, float] | float | None:
    if not raw:
        return None
    parts = [s.strip() for s in raw.split(",") if s.strip()]
    if len(parts) == 1:
        val = float(parts[0])
        if val <= 0:
            raise argparse.ArgumentTypeError(f"--target-size-mm must be positive, got {raw!r}")
        return val
    if len(parts) == 3:
        vals = tuple(float(x) for x in parts)
        if any(v <= 0 for v in vals):
            raise argparse.ArgumentTypeError(f"--target-size-mm values must be positive, got {raw!r}")
        return vals
    raise argparse.ArgumentTypeError(f"--target-size-mm expects 1 or 3 comma-separated mm values, got {raw!r}")


def _parse_measure_map(items: list[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"--measure-map entry must be KEY=RULE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "script",
        type=Path,
        help="Input .sculta script (or .glb/.gltf with --from-glb, or asset dir with --validate-only)",
    )
    parser.add_argument(
        "--from-glb",
        action="store_true",
        help="Treat positional input as an existing .glb/.gltf mesh (skip Sculta CLI; preserves baseColorTexture)",
    )
    parser.add_argument(
        "--target-size-mm",
        help="Optional metric bbox target in mm: either single max-extent scalar or Lx,Wy,Hz (e.g. 120,120,210)",
    )
    parser.add_argument(
        "--yaw-deg", type=float, default=0.0, help="Optional Z-axis rotation in degrees before centering"
    )
    parser.add_argument(
        "--allow-open-mesh",
        action="store_true",
        help="Allow non-watertight/open visual meshes when importing external GLB (--from-glb)",
    )
    parser.add_argument("--out-root", type=Path, help="Output Rigid root (writes <out-root>/<category>/<index>/)")
    parser.add_argument("--category", help="Object category (e.g. basket, ceramic_cup)")
    parser.add_argument("--index", type=int, default=0, help="5-digit object index (default: 0)")
    parser.add_argument("--spec", type=Path, help="Optional real2sim/objects/.../spec.json for mass & dimension checks")
    parser.add_argument(
        "--mass-kg", type=float, help="Override object mass in kg (defaults to spec.json mass_g / 1000)"
    )
    parser.add_argument(
        "--collision-mode",
        choices=("auto", "solid", "part_hulls", "hollow_polar", "hollow_rect"),
        default="auto",
        help="PhysX convex-hull synthesis strategy (default: auto)",
    )
    parser.add_argument("--primary-part", help="Explicit Sculta part name to map to /root/visual/model")
    parser.add_argument("--floor-z", type=float, help="Optional floor bottom Z offset in m (hollow_rect)")
    parser.add_argument("--floor-thickness", type=float, help="Optional floor thickness in m (hollow modes)")
    parser.add_argument("--wall-thickness", type=float, help="Optional wall thickness in m (hollow modes)")
    parser.add_argument("--corner-radius", type=float, help="Optional plan corner radius in m (hollow_rect)")
    parser.add_argument(
        "--min-collider-volume-cm3",
        type=float,
        default=0.1,
        help="Minimum non-primary part volume in cm^3 for part_hulls (default: 0.1; 0 disables volume pruning)",
    )
    parser.add_argument(
        "--measure-map",
        action="append",
        help="Explicit measurement mapping KEY=RULE (repeatable), e.g. 长=model_x",
    )
    parser.add_argument("--variant-of", help="Optional parent id for generalization variants (e.g. Rigid/basket/00000)")
    parser.add_argument(
        "--sculta-bin", help="Override Sculta CLI command (default: sculta or npx --no-install sculta-3d)"
    )
    parser.add_argument(
        "--unit", choices=("m", "cm", "mm", "um", "in", "ft"), help="Optional unit override passed to sculta"
    )
    parser.add_argument(
        "--no-strict", action="store_true", help="Disable Sculta --strict watertight gate (not recommended)"
    )
    parser.add_argument(
        "--fail-on-critique", action="store_true", help="Abort if Sculta --critique reports any finding"
    )
    parser.add_argument("--render-preview", type=Path, help="Optional path to save Sculta quad preview PNG")
    parser.add_argument("--draw-svg", type=Path, help="Optional path to save Sculta orthographic blueprint SVG")
    parser.add_argument("--keep-glb", type=Path, help="Optional path to save intermediate GLB")
    parser.add_argument(
        "--validate-only", action="store_true", help="Treat positional arg as an asset dir and validate it"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = parser.parse_args(argv)

    if args.validate_only:
        res = validate_rigid_asset(args.script, spec_path=args.spec, allow_open_mesh=args.allow_open_mesh)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            status = "PASS" if res["ok"] else "FAIL"
            print(f"{status} {args.script}: {json.dumps(res, ensure_ascii=False)}")
        return 0 if res["ok"] else 1

    if not args.out_root or not args.category:
        parser.error("--out-root and --category are required unless --validate-only is specified")

    target_size_mm = _parse_target_size_mm(args.target_size_mm)
    if args.from_glb:
        asset_dir, summary = build_asset_from_glb(
            args.script,
            args.out_root,
            category=args.category,
            index=args.index,
            spec_path=args.spec,
            mass_kg=args.mass_kg,
            collision_mode=args.collision_mode,
            primary_part=args.primary_part,
            floor_z=args.floor_z,
            floor_thickness=args.floor_thickness,
            wall_thickness=args.wall_thickness,
            corner_radius=args.corner_radius,
            min_collider_volume_cm3=args.min_collider_volume_cm3,
            measure_map=_parse_measure_map(args.measure_map),
            variant_of=args.variant_of,
            target_size_mm=target_size_mm,
            yaw_deg=args.yaw_deg,
            allow_open_mesh=args.allow_open_mesh,
        )
    else:
        asset_dir, summary = build_asset_from_sculta(
            args.script,
            args.out_root,
            category=args.category,
            index=args.index,
            spec_path=args.spec,
            mass_kg=args.mass_kg,
            collision_mode=args.collision_mode,
            primary_part=args.primary_part,
            floor_z=args.floor_z,
            floor_thickness=args.floor_thickness,
            wall_thickness=args.wall_thickness,
            corner_radius=args.corner_radius,
            min_collider_volume_cm3=args.min_collider_volume_cm3,
            measure_map=_parse_measure_map(args.measure_map),
            variant_of=args.variant_of,
            sculta_bin=args.sculta_bin,
            unit=args.unit,
            strict=not args.no_strict,
            fail_on_critique=args.fail_on_critique,
            render_preview=args.render_preview,
            draw_svg=args.draw_svg,
            keep_glb=args.keep_glb,
            target_size_mm=target_size_mm,
            yaw_deg=args.yaw_deg,
        )
    if args.json:
        print(json.dumps({"asset_dir": str(asset_dir), **summary["validation"]}, indent=2, ensure_ascii=False))
    else:
        v = summary["validation"]
        p = summary["sculta"]
        print(
            f"OK {asset_dir}: mode={p['collision_mode']} parts={v['visual_parts']} "
            f"hulls={v['num_colliders']} (max {v['max_collider_verts']} verts) "
            f"cavity_probes={p['hull_stats']['cavity_probes_checked']} "
            f"stability_margin={v['stability_margin_mm']} mm "
            f"measurements_mm={v['measurements_mm']} mass={v['mass_kg']} kg"
        )
        for w in v["warnings"]:
            print(f"  WARN: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
