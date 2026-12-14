#!/usr/bin/env python3
"""Zero-RAM memmap tomography slicer for multi-GB 3DGS / point-cloud `.ply` files.

Streams binary (and ASCII fallback) `.ply` files via `np.memmap` in fixed-size chunks
(default 1M Gaussians/chunk, ~50–100 MB peak RAM even for >5 GB 3DGS reconstructions) to
render metric-calibrated orthographic slices along Z (floorplans / BEV), X (YZ elevations),
or Y (XZ elevations), plus sidecar JSON with exact world<->pixel coordinates.

Usage:
    # Inspect PLY bounds and auto-detect floor / tabletop / ceiling Z peaks:
    python scripts/scenes/ply_tomography.py info /data/scene-3dgs/point_cloud.ply

    # Render multiple horizontal Z slices in a single streaming pass:
    python scripts/scenes/ply_tomography.py slice point_cloud.ply \\
        --axis z --levels 0.1,0.75,1.5,4.4,5.8 --thickness 0.20 \\
        --resolution 0.02 --out real2sim/scenes/<scene>/tomography/

    # Render a single XZ elevation slice at y = 0.0 m:
    python scripts/scenes/ply_tomography.py slice point_cloud.ply \\
        --axis y --pos 0.0 --thickness 0.30 --resolution 0.02 --out section_y0.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw

SH_C0 = 0.28209479177387814  # 1 / (2 * sqrt(pi)) for 3DGS SH0 f_dc -> RGB
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

# PLY scalar type -> NumPy dtype base code (endianness prefix '<' or '>' added at parse time)
PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

AXIS_PLANES = {
    "z": (2, 0, 1, "x", "y"),  # slice along Z -> image X=x, image Y=y (top-down BEV)
    "x": (0, 1, 2, "y", "z"),  # slice along X -> image X=y, image Y=z (YZ elevation)
    "y": (1, 0, 2, "x", "z"),  # slice along Y -> image X=x, image Y=z (XZ elevation)
}


@dataclass
class PlyHeader:
    path: Path
    fmt: str  # "binary_little_endian" | "binary_big_endian" | "ascii"
    vertex_count: int
    dtype: np.dtype
    data_offset: int
    properties: list[str]
    file_size: int
    pre_vertex_skip_lines: int = 0


def parse_ply_header(path: Path) -> PlyHeader:
    """Parse a PLY header and return the vertex element layout and byte offset."""
    path = Path(path)
    file_size = path.stat().st_size
    fmt: str | None = None
    vertex_count: int | None = None
    current_element: str | None = None
    vertex_props: list[tuple[str, str]] = []
    pre_vertex_elements: list[tuple[str, int, list[tuple[str, str]]]] = []
    seen_vertex = False

    with path.open("rb") as f:
        first = f.readline().decode("ascii", errors="replace").strip()
        if first != "ply":
            raise ValueError(f"Not a PLY file (first line {first!r}): {path}")
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF before end_header in {path}")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                data_offset = f.tell()
                break
            if not line or line.startswith("comment") or line.startswith("obj_info"):
                continue
            parts = line.split()
            kw = parts[0]
            if kw == "format":
                fmt = parts[1]
            elif kw == "element":
                current_element = parts[1]
                count = int(parts[2])
                if current_element == "vertex":
                    vertex_count = count
                    seen_vertex = True
                elif not seen_vertex:
                    pre_vertex_elements.append((current_element, count, []))
            elif kw == "property":
                if parts[1] == "list":
                    if current_element == "vertex":
                        raise ValueError("List properties inside 'vertex' element are not supported for memmap slicing")
                    if not seen_vertex and fmt != "ascii":
                        raise ValueError(
                            f"List property inside pre-vertex element {current_element!r} "
                            "is not supported for binary memmap"
                        )
                    continue
                ptype, pname = parts[1], parts[2]
                if ptype not in PLY_TYPE_MAP:
                    raise ValueError(f"Unsupported PLY property type {ptype!r} for {pname!r}")
                if current_element == "vertex":
                    vertex_props.append((pname, PLY_TYPE_MAP[ptype]))
                elif not seen_vertex and pre_vertex_elements:
                    pre_vertex_elements[-1][2].append((pname, PLY_TYPE_MAP[ptype]))

    if fmt not in ("binary_little_endian", "binary_big_endian", "ascii"):
        raise ValueError(f"Unsupported PLY format {fmt!r} in {path}")
    if vertex_count is None or not vertex_props:
        raise ValueError(f"PLY file missing 'element vertex' or properties: {path}")

    endian = "<" if fmt == "binary_little_endian" else ">" if fmt == "binary_big_endian" else "="
    pre_vertex_skip_lines = 0
    if pre_vertex_elements:
        if fmt == "ascii":
            pre_vertex_skip_lines = sum(cnt for _, cnt, _ in pre_vertex_elements)
        else:
            for _, cnt, props in pre_vertex_elements:
                dt_pre = np.dtype([(n, endian + code) for n, code in props])
                data_offset += cnt * dt_pre.itemsize

    dtype = np.dtype([(n, endian + code) for n, code in vertex_props])
    prop_names = [n for n, _ in vertex_props]
    for req in ("x", "y", "z"):
        if req not in prop_names:
            raise ValueError(f"PLY vertex element missing required coordinate property {req!r}")

    if fmt != "ascii":
        needed = data_offset + vertex_count * dtype.itemsize
        if needed > file_size:
            raise ValueError(f"Truncated binary PLY {path}: header requires {needed} bytes, file has {file_size} bytes")

    return PlyHeader(
        path=path,
        fmt=fmt,
        vertex_count=vertex_count,
        dtype=dtype,
        data_offset=data_offset,
        properties=prop_names,
        file_size=file_size,
        pre_vertex_skip_lines=pre_vertex_skip_lines,
    )


def load_transform_matrix(transform_path: Path | None = None, y_up_to_z_up: bool = False) -> np.ndarray:
    """Build a 4x4 world transform matrix from optional JSON file and/or Y-up->Z-up conversion."""
    mat = np.eye(4, dtype=np.float64)
    if transform_path is not None:
        raw = json.loads(Path(transform_path).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            mat = np.asarray(raw, dtype=np.float64).reshape(4, 4)
        elif isinstance(raw, dict):
            if "matrix" in raw:
                mat = np.asarray(raw["matrix"], dtype=np.float64).reshape(4, 4)
            else:
                r = np.asarray(raw.get("R", np.eye(3)), dtype=np.float64).reshape(3, 3)
                s = float(raw.get("scale", 1.0))
                t = np.asarray(raw.get("t", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :3] = s * r
                mat[:3, 3] = t
        else:
            raise ValueError(f"Unrecognized transform JSON structure in {transform_path}")
    if y_up_to_z_up:
        conv = np.eye(4, dtype=np.float64)
        conv[:3, :3] = Y_UP_TO_Z_UP
        mat = conv @ mat
    return mat


def iter_ply_chunks(
    header: PlyHeader,
    *,
    chunk_size: int = 1_000_000,
    min_opacity: float | None = 0.05,
    max_scale: float | None = None,
    transform: np.ndarray | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]:
    """Yield `(xyz (K,3) float64, rgb (K,3) float32 in [0,1] or None, weights (K,) float32)` chunks.

    Uses `np.memmap` for binary PLY files so peak memory stays bounded by `chunk_size`.
    """
    props = set(header.properties)
    has_opacity = "opacity" in props
    has_scale = all(k in props for k in ("scale_0", "scale_1", "scale_2"))
    has_sh0 = all(k in props for k in ("f_dc_0", "f_dc_1", "f_dc_2"))
    has_rgb = all(k in props for k in ("red", "green", "blue"))
    rgb_is_int = has_rgb and header.dtype["red"].kind in ("u", "i")
    rgb_int_scale = float(np.iinfo(header.dtype["red"]).max) if rgb_is_int else 255.0
    rot = None if transform is None else transform[:3, :3]
    trans = None if transform is None else transform[:3, 3]
    is_identity = transform is None or np.allclose(transform, np.eye(4))

    def process_structured(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
        n = len(chunk)
        if n == 0:
            return None
        mask = np.ones(n, dtype=bool)
        weights: np.ndarray | None = None

        if has_opacity:
            op_raw = np.asarray(chunk["opacity"], dtype=np.float32)
            op_finite = np.isfinite(op_raw)
            op = np.where(op_finite, 1.0 / (1.0 + np.exp(-np.clip(np.where(op_finite, op_raw, 0.0), -30.0, 30.0))), 0.0)
            mask &= op_finite
            if min_opacity is not None and min_opacity > 0.0:
                mask &= op >= min_opacity
            weights = op.astype(np.float32)
        if has_scale and max_scale is not None:
            s0 = np.asarray(chunk["scale_0"], dtype=np.float32)
            s1 = np.asarray(chunk["scale_1"], dtype=np.float32)
            s2 = np.asarray(chunk["scale_2"], dtype=np.float32)
            s_fin = np.isfinite(s0) & np.isfinite(s1) & np.isfinite(s2)
            mask &= s_fin
            es0 = np.exp(np.clip(np.where(s_fin, s0, 0.0), -20.0, 20.0))
            es1 = np.exp(np.clip(np.where(s_fin, s1, 0.0), -20.0, 20.0))
            es2 = np.exp(np.clip(np.where(s_fin, s2, 0.0), -20.0, 20.0))
            mask &= np.maximum(np.maximum(es0, es1), es2) <= max_scale

        if not np.any(mask):
            return None

        sub = chunk[mask]
        xyz = np.column_stack(
            [
                np.asarray(sub["x"], dtype=np.float64),
                np.asarray(sub["y"], dtype=np.float64),
                np.asarray(sub["z"], dtype=np.float64),
            ]
        )
        finite = np.all(np.isfinite(xyz), axis=1)
        if not np.all(finite):
            xyz = xyz[finite]
            sub = sub[finite]
            if weights is not None:
                weights = weights[mask][finite]
        elif weights is not None:
            weights = weights[mask]

        if len(xyz) == 0:
            return None

        if not is_identity and rot is not None and trans is not None:
            xyz = xyz @ rot.T + trans

        rgb: np.ndarray | None = None
        if has_sh0:
            dc = np.column_stack(
                [
                    np.asarray(sub["f_dc_0"], dtype=np.float32),
                    np.asarray(sub["f_dc_1"], dtype=np.float32),
                    np.asarray(sub["f_dc_2"], dtype=np.float32),
                ]
            )
            bad_c = ~np.all(np.isfinite(dc), axis=1)
            if np.any(bad_c):
                dc = np.where(np.isfinite(dc), dc, 0.0)
            rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
        elif has_rgb:
            c = np.column_stack(
                [
                    np.asarray(sub["red"], dtype=np.float32),
                    np.asarray(sub["green"], dtype=np.float32),
                    np.asarray(sub["blue"], dtype=np.float32),
                ]
            )
            c = np.where(np.isfinite(c), c, 0.0)
            if rgb_is_int:
                c = c / rgb_int_scale
            elif float(np.max(c)) > 1.0:
                c = c / 255.0
            rgb = np.clip(c, 0.0, 1.0)

        if weights is None:
            weights = np.ones(len(xyz), dtype=np.float32)
        return xyz, rgb, weights

    if header.fmt == "ascii":
        with header.path.open("rb") as f:
            f.seek(header.data_offset)
            for _ in range(header.pre_vertex_skip_lines):
                if not f.readline():
                    break
            remaining = header.vertex_count
            while remaining > 0:
                take = min(chunk_size, remaining)
                lines = []
                for _ in range(take):
                    raw = f.readline()
                    if not raw:
                        break
                    lines.append(raw.decode("ascii", errors="replace").split())
                remaining -= len(lines)
                if not lines:
                    break
                arr = np.zeros(len(lines), dtype=header.dtype)
                for col_i, pname in enumerate(header.properties):
                    arr[pname] = np.array([float(row[col_i]) for row in lines], dtype=header.dtype[pname])
                out = process_structured(arr)
                if out is not None:
                    yield out
    else:
        mm = np.memmap(
            header.path,
            mode="r",
            offset=header.data_offset,
            shape=(header.vertex_count,),
            dtype=header.dtype,
        )
        try:
            for start in range(0, header.vertex_count, chunk_size):
                end = min(start + chunk_size, header.vertex_count)
                out = process_structured(mm[start:end])
                if out is not None:
                    yield out
        finally:
            del mm


def inspect_ply(
    ply_path: Path,
    *,
    chunk_size: int = 1_000_000,
    min_opacity: float | None = 0.05,
    max_scale: float | None = None,
    transform: np.ndarray | None = None,
    z_bin_m: float = 0.05,
) -> dict[str, Any]:
    """Stream a PLY to compute bounds, filtered point count, and exact O(1)-RAM Z-density elevation peaks."""
    header = parse_ply_header(ply_path)
    lo = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    filtered_count = 0
    bin_w = max(float(z_bin_m), 0.005)
    z_hist: dict[int, int] = {}

    for xyz, _, _ in iter_ply_chunks(
        header,
        chunk_size=chunk_size,
        min_opacity=min_opacity,
        max_scale=max_scale,
        transform=transform,
    ):
        filtered_count += len(xyz)
        lo = np.minimum(lo, xyz.min(axis=0))
        hi = np.maximum(hi, xyz.max(axis=0))
        bins, cnts = np.unique(np.floor(xyz[:, 2] / bin_w).astype(np.int64), return_counts=True)
        for b, c in zip(bins.tolist(), cnts.tolist()):
            z_hist[b] = z_hist.get(b, 0) + c

    peaks: list[dict[str, float]] = []
    if filtered_count > 0 and z_hist:
        for b, cnt in sorted(z_hist.items(), key=lambda kv: kv[1], reverse=True):
            zc = (b + 0.5) * bin_w
            if all(abs(zc - p["z_m"]) >= 0.25 for p in peaks):
                peaks.append({"z_m": round(zc, 3), "fraction": round(float(cnt) / filtered_count, 4)})
            if len(peaks) >= 8:
                break
        peaks.sort(key=lambda p: p["z_m"])

    return {
        "ply_path": str(header.path),
        "format": header.fmt,
        "file_size_mb": round(header.file_size / (1024.0 * 1024.0), 2),
        "total_vertices": header.vertex_count,
        "filtered_vertices": filtered_count,
        "properties": header.properties,
        "bounds_min_m": lo.round(4).tolist() if filtered_count else None,
        "bounds_max_m": hi.round(4).tolist() if filtered_count else None,
        "size_m": (hi - lo).round(4).tolist() if filtered_count else None,
        "z_elevation_peaks": peaks,
    }


def _draw_metric_grid(
    img: Image.Image,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    resolution: float,
    grid_step: float,
    u_label: str,
    v_label: str,
    title: str,
) -> Image.Image:
    """Overlay crisp 1 m / 5 m metric gridlines, origin axes, and coordinate legend onto a slice image."""
    w, h = img.size
    out = img.convert("RGB")
    draw = ImageDraw.Draw(out)

    def u_to_x(u: float) -> int:
        return int(math.floor((u - u_min) / resolution))

    def v_to_y(v: float) -> int:
        return int(math.floor((v_max - v) / resolution))

    if grid_step > 0:
        major_step = grid_step * 5.0
        u0 = math.floor(u_min / grid_step) * grid_step
        u = u0
        while u <= u_max + 1e-6:
            x = u_to_x(u)
            if 0 <= x < w:
                is_origin = abs(u) < 1e-4
                is_major = abs((u / major_step) - round(u / major_step)) < 1e-4
                col = (220, 70, 70) if is_origin else (95, 115, 135) if is_major else (55, 62, 72)
                draw.line([(x, 0), (x, h - 1)], fill=col, width=2 if is_origin else 1)
                if is_major or is_origin:
                    draw.text((min(x + 3, max(0, w - 40)), max(2, h - 14)), f"{u_label}={u:.0f}", fill=(225, 230, 240))
            u += grid_step

        v0 = math.floor(v_min / grid_step) * grid_step
        v = v0
        while v <= v_max + 1e-6:
            y = v_to_y(v)
            if 0 <= y < h:
                is_origin = abs(v) < 1e-4
                is_major = abs((v / major_step) - round(v / major_step)) < 1e-4
                col = (70, 200, 90) if is_origin else (95, 115, 135) if is_major else (55, 62, 72)
                draw.line([(0, y), (w - 1, y)], fill=col, width=2 if is_origin else 1)
                if is_major or is_origin:
                    draw.text((4, max(2, y - 12)), f"{v_label}={v:.0f}", fill=(225, 230, 240))
            v += grid_step

    # Banner header with slice info & scale bar (skip on tiny thumbnails so banner doesn't cover data)
    if h >= 32:
        draw.rectangle([(0, 0), (w - 1, 20)], fill=(18, 22, 28))
        draw.text((6, 4), title, fill=(240, 245, 250))

        bar_px = int(round(1.0 / resolution))
        if 10 <= bar_px <= w // 2:
            bx1 = w - 12
            bx0 = bx1 - bar_px
            by = 10
            draw.line([(bx0, by), (bx1, by)], fill=(255, 220, 90), width=3)
            draw.text((max(4, bx0 - 34), 4), "1.0m", fill=(255, 220, 90))
    return out


def render_tomography_slices(
    ply_path: Path,
    *,
    axis: str = "z",
    levels: list[float],
    thickness: float = 0.20,
    resolution: float = 0.02,
    out_path: Path,
    bounds: tuple[float, float, float, float] | None = None,
    color_mode: str = "rgb",
    grid_step: float = 1.0,
    min_opacity: float | None = 0.05,
    max_scale: float | None = None,
    transform: np.ndarray | None = None,
    chunk_size: int = 1_000_000,
    max_image_dim: int = 4096,
) -> list[dict[str, Any]]:
    """Render one or more tomography slices in a single streaming pass over `ply_path`.

    Returns a list of sidecar metadata dicts (also written next to each PNG as `<stem>.json`).
    """
    if axis not in AXIS_PLANES:
        raise ValueError(f"Unsupported axis {axis!r}; expected one of 'z', 'x', 'y'")
    if not levels:
        raise ValueError("At least one slice level must be provided")
    if thickness <= 0 or resolution <= 0:
        raise ValueError("thickness and resolution must be positive")

    s_idx, u_idx, v_idx, u_name, v_name = AXIS_PLANES[axis]
    header = parse_ply_header(ply_path)
    half_t = 0.5 * thickness

    # Pass 1 (only when bounds not provided): determine global filtered (u, v) bounds across requested slabs.
    if bounds is None:
        u_min, u_max = np.inf, -np.inf
        v_min, v_max = np.inf, -np.inf
        for xyz, _, _ in iter_ply_chunks(
            header,
            chunk_size=chunk_size,
            min_opacity=min_opacity,
            max_scale=max_scale,
            transform=transform,
        ):
            sv = xyz[:, s_idx]
            # O(chunk_size) 1D accumulator avoids (chunk_size, len(levels)) memory spikes when many levels are passed.
            in_any = np.zeros(len(sv), dtype=bool)
            for pos in levels:
                in_any |= np.abs(sv - pos) <= half_t
            if not np.any(in_any):
                continue
            pts = xyz[in_any]
            u_min = min(u_min, float(pts[:, u_idx].min()))
            u_max = max(u_max, float(pts[:, u_idx].max()))
            v_min = min(v_min, float(pts[:, v_idx].min()))
            v_max = max(v_max, float(pts[:, v_idx].max()))
        if not np.isfinite(u_min):
            # Empty slabs: create small default bounds around origin so caller still gets deterministic output.
            u_min, u_max, v_min, v_max = -1.0, 1.0, -1.0, 1.0
        else:
            pad = max(0.25, 2.0 * resolution)
            u_min -= pad
            u_max += pad
            v_min -= pad
            v_max += pad
    else:
        u_min, u_max, v_min, v_max = (float(x) for x in bounds)
        if u_max <= u_min or v_max <= v_min:
            raise ValueError(f"Invalid bounds: {bounds}")

    # Compute image grid dimensions, auto-clamping resolution if image would exceed max_image_dim.
    span_u = u_max - u_min
    span_v = v_max - v_min
    eff_res = float(resolution)
    w = max(16, int(math.ceil(span_u / eff_res)))
    h = max(16, int(math.ceil(span_v / eff_res)))
    if max(w, h) > max_image_dim:
        eff_res = max(span_u, span_v) / float(max_image_dim)
        w = max(16, int(math.ceil(span_u / eff_res)))
        h = max(16, int(math.ceil(span_v / eff_res)))

    # Allocate per-slice accumulators (small 2D images, NOT point clouds!).
    n_slices = len(levels)
    weight_acc = [np.zeros((h, w), dtype=np.float32) for _ in range(n_slices)]
    rgb_acc = [np.zeros((h, w, 3), dtype=np.float32) for _ in range(n_slices)]
    counts = [0 for _ in range(n_slices)]
    saw_color = False
    filtered_total = 0

    # Single streaming pass over all chunks for ALL levels!
    for xyz, rgb, weights in iter_ply_chunks(
        header,
        chunk_size=chunk_size,
        min_opacity=min_opacity,
        max_scale=max_scale,
        transform=transform,
    ):
        filtered_total += len(xyz)
        if rgb is not None:
            saw_color = True
        sv = xyz[:, s_idx]
        for si, pos in enumerate(levels):
            m = np.abs(sv - pos) <= half_t
            if not np.any(m):
                continue
            u = xyz[m, u_idx]
            v = xyz[m, v_idx]
            px = np.floor((u - u_min) / eff_res).astype(np.int64)
            py = np.floor((v_max - v) / eff_res).astype(np.int64)
            in_img = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not np.any(in_img):
                continue
            px = px[in_img]
            py = py[in_img]
            wt = weights[m][in_img] if weights is not None else np.ones(len(px), dtype=np.float32)
            counts[si] += int(len(px))
            np.add.at(weight_acc[si], (py, px), wt)
            if rgb is not None and color_mode == "rgb":
                col = rgb[m][in_img] * wt[:, None]
                np.add.at(rgb_acc[si], (py, px), col)

    out_path = Path(out_path)
    single_file = len(levels) == 1 and out_path.suffix.lower() == ".png"
    if single_file:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    used_png_names: set[str] = set()
    use_rgb = color_mode == "rgb" and saw_color
    for si, pos in enumerate(levels):
        w_map = weight_acc[si]
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        nz = w_map > 0
        if np.any(nz):
            if use_rgb:
                avg = rgb_acc[si][nz] / np.maximum(w_map[nz, None], 1e-6)
                # Boost faint sparse regions subtly via log density alpha over dark slate background
                norm_d = np.log1p(w_map[nz]) / max(float(np.log1p(np.percentile(w_map[nz], 98))), 1e-4)
                alpha = np.clip(0.35 + 0.65 * norm_d, 0.35, 1.0)[:, None]
                blended = alpha * (avg * 255.0) + (1.0 - alpha) * 24.0
                canvas[nz] = np.clip(blended, 0, 255).astype(np.uint8)
            else:
                norm_d = np.log1p(w_map[nz]) / max(float(np.log1p(np.percentile(w_map[nz], 99))), 1e-4)
                val = np.clip(norm_d, 0.0, 1.0)
                # Warm amber-white density ramp on dark slate background
                r_ch = np.clip(40 + 215 * np.power(val, 0.65), 0, 255)
                g_ch = np.clip(35 + 205 * np.power(val, 0.95), 0, 255)
                b_ch = np.clip(45 + 165 * np.power(val, 1.50), 0, 255)
                canvas[nz] = np.column_stack([r_ch, g_ch, b_ch]).astype(np.uint8)

        title = (
            f"PLY Tomography {axis.upper()}={pos:+.2f}m (+/-{half_t:.2f}m) | "
            f"{eff_res * 100:.1f}cm/px | {counts[si]:,} pts"
        )
        img = _draw_metric_grid(
            Image.fromarray(canvas, mode="RGB"),
            u_min,
            u_max,
            v_min,
            v_max,
            eff_res,
            grid_step,
            u_name,
            v_name,
            title,
        )

        if single_file:
            png_file = out_path
        else:
            tag = f"{pos:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")
            fname = f"slice_{axis}_{tag}m.png"
            if fname in used_png_names:
                tag = f"{pos:+.4f}".replace("+", "p").replace("-", "m").replace(".", "_")
                fname = f"slice_{axis}_{tag}m.png"
            if fname in used_png_names:
                fname = f"slice_{axis}_{tag}m_{si:02d}.png"
            used_png_names.add(fname)
            png_file = out_path / fname
        img.save(png_file)

        sidecar = {
            "ply_path": str(header.path),
            "image_path": str(png_file),
            "axis": axis,
            "u_axis": u_name,
            "v_axis": v_name,
            "slice_center_m": float(pos),
            "thickness_m": float(thickness),
            "slab_range_m": [round(pos - half_t, 4), round(pos + half_t, 4)],
            "meters_per_pixel": round(eff_res, 6),
            "image_width_px": w,
            "image_height_px": h,
            "world_bounds": {
                "u_min": round(u_min, 4),
                "u_max": round(u_max, 4),
                "v_min": round(v_min, 4),
                "v_max": round(v_max, 4),
            },
            "pixel_to_world": (
                f"{u_name} = u_min + (px + 0.5) * meters_per_pixel; {v_name} = v_max - (py + 0.5) * meters_per_pixel"
            ),
            "point_count": counts[si],
            "total_vertices": header.vertex_count,
            "filtered_vertices": filtered_total,
            "color_mode": "rgb" if use_rgb else "density",
        }
        json_file = png_file.with_suffix(".json")
        json_file.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        results.append(sidecar)

    return results


def _parse_bounds(text: str | None) -> tuple[float, float, float, float] | None:
    if not text:
        return None
    parts = [float(v.strip()) for v in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--bounds must be u_min,u_max,v_min,v_max")
    return (parts[0], parts[1], parts[2], parts[3])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Inspect PLY header, filtered bounds, and Z-elevation peaks")
    p_info.add_argument("ply", type=Path)
    p_info.add_argument("--min-opacity", type=float, default=0.05)
    p_info.add_argument("--max-scale", type=float, default=None)
    p_info.add_argument("--transform", type=Path, default=None, help="Optional 4x4 Sim(3) transform JSON")
    p_info.add_argument("--y-up-to-z-up", action="store_true", help="Convert glTF/COLMAP Y-up to Z-up")
    p_info.add_argument("--chunk-size", type=int, default=1_000_000)

    p_slice = sub.add_parser("slice", help="Render metric tomography slice(s) + sidecar JSON via memmap")
    p_slice.add_argument("ply", type=Path)
    p_slice.add_argument("--axis", choices=("z", "x", "y"), default="z")
    grp = p_slice.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pos", type=float, help="Single slice center coordinate in metres")
    grp.add_argument("--levels", type=str, help="Comma-separated slice centers in metres, e.g. 0.1,0.75,1.5,4.4")
    p_slice.add_argument("--thickness", type=float, default=0.20, help="Full slab thickness in metres (default: 0.20)")
    p_slice.add_argument("--resolution", type=float, default=0.02, help="Metres per pixel (default: 0.02)")
    p_slice.add_argument("--bounds", type=str, default=None, help="Optional u_min,u_max,v_min,v_max in metres")
    p_slice.add_argument("--color-mode", choices=("rgb", "density"), default="rgb")
    p_slice.add_argument("--grid-step", type=float, default=1.0, help="Metric grid spacing in m (0 disables)")
    p_slice.add_argument("--min-opacity", type=float, default=0.05)
    p_slice.add_argument("--max-scale", type=float, default=None)
    p_slice.add_argument("--transform", type=Path, default=None, help="Optional 4x4 Sim(3) transform JSON")
    p_slice.add_argument("--y-up-to-z-up", action="store_true", help="Convert Y-up to Z-up")
    p_slice.add_argument("--chunk-size", type=int, default=1_000_000)
    p_slice.add_argument("--out", type=Path, required=True, help="Output PNG (single) or directory (multi-level)")

    args = parser.parse_args(argv)
    transform = load_transform_matrix(args.transform, y_up_to_z_up=args.y_up_to_z_up)

    if args.cmd == "info":
        report = inspect_ply(
            args.ply,
            chunk_size=args.chunk_size,
            min_opacity=args.min_opacity,
            max_scale=args.max_scale,
            transform=transform,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    levels = [args.pos] if args.pos is not None else [float(x.strip()) for x in args.levels.split(",") if x.strip()]
    results = render_tomography_slices(
        args.ply,
        axis=args.axis,
        levels=levels,
        thickness=args.thickness,
        resolution=args.resolution,
        out_path=args.out,
        bounds=_parse_bounds(args.bounds),
        color_mode=args.color_mode,
        grid_step=args.grid_step,
        min_opacity=args.min_opacity,
        max_scale=args.max_scale,
        transform=transform,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
