"""Shared lightweight helpers for ``scripts/datagen/*`` (pure stdlib at import time).

Centralizes canonical camera mappings, JPEG framing validation, metric depth quantization,
parallel SHA-256 tree hashing, atomic JSON writes, excluded-episode manifest parsing, and
PyAV sparse-frame decoding. Heavy libraries (``numpy``, ``av``) are imported lazily inside
the functions that require them so lightweight callers stay fast and dependency-free.

Note: ``scripts/datagen/pre_upload_check.py`` intentionally remains pure stdlib standalone
for ``test_skills_api.py`` and does not import this module.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

# Canonical raw HDF5 camera stream key -> dashboard/preview short name.
CAM_MAP: dict[str, str] = {
    "cam_head": "head",
    "cam_head_right": "head_right",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
}
CAM_ORDER: tuple[str, ...] = tuple(dict.fromkeys(CAM_MAP.values()))

# Canonical LeRobot v3 video feature key -> dashboard/preview short name.
LEROBOT_CAM_MAP: dict[str, str] = {
    "observation.images.cam_high": "head",
    "observation.images.cam_head": "head",
    "observation.images.head": "head",
    "observation.images.cam_high_right": "head_right",
    "observation.images.cam_head_right": "head_right",
    "observation.images.head_right": "head_right",
    "observation.images.cam_left_wrist": "left_wrist",
    "observation.images.left_wrist": "left_wrist",
    "observation.images.cam_right_wrist": "right_wrist",
    "observation.images.right_wrist": "right_wrist",
}

DEPTH_SCALE_MM = 1000.0
DEPTH_MAX_MM = 65535


def camera_aliases(name: str) -> set[str]:
    """Return equivalent raw/LeRobot camera key aliases (e.g. ``cam_high`` <-> ``cam_head``)."""
    short = name.removeprefix("observation.images.")
    aliases = {name, short}
    if short == "cam_high":
        aliases.add("cam_head")
    elif short == "cam_head":
        aliases.add("cam_high")
    elif short == "cam_high_right":
        aliases.add("cam_head_right")
    elif short == "cam_head_right":
        aliases.add("cam_high_right")
    return aliases


def valid_jpeg_bytes(buf: Any) -> bool:
    """Return True if ``buf`` (ignoring trailing NUL padding) is bounded by JPEG SOI/EOI markers."""
    raw = buf.tobytes() if hasattr(buf, "tobytes") else bytes(buf)
    end = len(raw)
    while end > 0 and raw[end - 1] == 0:
        end -= 1
    return end >= 4 and raw[0] == 0xFF and raw[1] == 0xD8 and raw[end - 2] == 0xFF and raw[end - 1] == 0xD9


def depth_m_to_uint16_mm(depth_m: Any):
    """Quantize metric depth (m) to uint16 millimetres (0 = invalid/non-finite/non-positive, max 65535 mm)."""
    import numpy as np

    raw = np.asarray(depth_m)
    if raw.dtype == np.uint16:
        return np.array(raw, dtype=np.uint16, copy=True)
    arr = np.asarray(raw, dtype=np.float32)
    # One dense working buffer; avoid gathering and scattering almost every pixel.
    # Bound in metres before multiplying (also handles finite float32 extremes).
    scaled = np.empty_like(arr)
    np.clip(arr, 0, DEPTH_MAX_MM / DEPTH_SCALE_MM, out=scaled)
    np.copyto(scaled, 0, where=~np.isfinite(arr))
    np.multiply(scaled, DEPTH_SCALE_MM, out=scaled)
    return np.rint(scaled, out=scaled).astype(np.uint16)


def sha256_file(path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a single file."""
    with open(path, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sha256_tree(
    root: Path | str,
    *,
    exclude_names: tuple[str, ...] = ("sha256.json",),
    exclude_fn: Callable[[str], bool] | None = None,
    max_workers: int | None = None,
    use_native: bool = True,
) -> dict[str, str]:
    """Compute sorted ``{relative_posix_path: sha256_hex}`` for every file under ``root``."""
    root_path = Path(root)
    if use_native and exclude_fn is None:
        try:
            from src import ofw_native as _ofw_native

            native_sums = _ofw_native.native_sha256_dir(root_path, exclude_names=exclude_names)
            if native_sums is not None:
                return dict(sorted(native_sums.items()))
        except Exception:
            pass

    excluded = set(exclude_names)
    files = sorted(
        p
        for p in root_path.rglob("*")
        if p.is_file() and p.name not in excluded and (exclude_fn is None or not exclude_fn(p.name))
    )
    workers = max_workers if max_workers is not None else min(16, max(1, os.cpu_count() or 4))
    if len(files) > 4 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            digests = list(pool.map(sha256_file, files))
    else:
        digests = [sha256_file(p) for p in files]
    return {p.relative_to(root_path).as_posix(): d for p, d in zip(files, digests)}


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    trailing_newline: bool = True,
    tmp_suffix: str = ".tmp",
) -> Path:
    """Atomically write JSON to ``path`` via a sibling temp file + ``os.replace``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}{tmp_suffix}")
    text = json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent)
    if trailing_newline:
        text += "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def coerce_ep_index(value: Any, source: Any = "exclude") -> int:
    """Validate and coerce an episode index value to a non-negative integer."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean value {value!r} is not a valid episode index in {source}")
    if isinstance(value, float):
        raise ValueError(f"Float value {value!r} is not a valid episode index in {source}")
    idx = int(value)
    if idx < 0:
        raise ValueError(f"Negative episode index {idx} is not valid in {source}")
    return idx


def parse_excluded_episodes(obj: Any, source: Any = "<json>") -> set[int]:
    """Parse an exclusion payload (list, OpenWAM ``episode_indices``, or scan report) into a set of indices."""
    if isinstance(obj, list):
        return {coerce_ep_index(x, source) for x in obj}
    if isinstance(obj, dict):
        for key in ("episode_indices", "excluded_episode_indices", "excluded"):
            if isinstance(obj.get(key), list):
                return {coerce_ep_index(x, source) for x in obj[key]}
        if isinstance(obj.get("records"), list) and "dropped" in obj:
            raise ValueError(
                f"Unrecognized exclusion list format in {source}: appears to be a pre-export raw-path audit log "
                f"('dropped'/'records'), not an exported LeRobot episode-index list"
            )
    raise ValueError(f"Unrecognized exclusion list format in {source}")


def _iter_video_sampled_av_sequential(
    video_path: Path,
    spans: list[tuple[int, float, float, int]],
    targets: dict[int, set[int]],
    fps: float,
    on_frame: Callable[[Any, int, int], Any] | None = None,
) -> dict[int, list[Any]]:
    import av

    out: dict[int, list[Any]] = {ep: [] for ep, *_ in spans}
    ep_rel_count: dict[int, int] = {ep: 0 for ep, *_ in spans}
    span_i = 0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        frame_num = 0
        for frame in container.decode(stream):
            t = (
                float(frame.pts * stream.time_base)
                if (frame.pts is not None and stream.time_base is not None)
                else (frame_num / fps)
            )
            frame_num += 1
            while span_i < len(spans) and t >= spans[span_i][2] - 1e-6:
                span_i += 1
            if span_i >= len(spans):
                break
            ep, start, _, ep_len = spans[span_i]
            if t < start - 1e-6:
                continue
            rel_idx = ep_rel_count[ep]
            ep_rel_count[ep] = rel_idx + 1
            if rel_idx >= ep_len:
                continue
            if rel_idx in targets[ep]:
                rgb = frame.to_ndarray(format="rgb24")
                out[ep].append(on_frame(rgb, ep, rel_idx) if on_frame is not None else (rel_idx, rgb))
    return out


def iter_video_sampled_av(
    video_path: Path,
    spans: list[tuple[int, float, float, int]],
    targets: dict[int, set[int]],
    fps: float,
    on_frame: Callable[[Any, int, int], Any] | None = None,
) -> dict[int, list[Any]]:
    """Decode sampled RGB frames with PyAV, using keyframe seeking for sparse targets.

    Falls back to sequential PyAV decode when sampling is dense (>= 35% of frames), when PTS or
    time_base is missing, when a seek overshoots, or when seeking raises.
    """
    import av

    target_list: list[tuple[float, int, int]] = []
    total_span_frames = 0
    for ep, start, _, ep_len in spans:
        total_span_frames += ep_len
        for rel_idx in sorted(targets.get(ep) or ()):
            if 0 <= rel_idx < ep_len:
                target_list.append((start + rel_idx / fps, ep, rel_idx))
    if not target_list:
        return {ep: [] for ep, *_ in spans}
    target_list.sort(key=lambda x: (x[0], x[1], x[2]))

    if total_span_frames > 0 and len(target_list) >= total_span_frames * 0.35:
        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps, on_frame=on_frame)

    out: dict[int, list[Any]] = {ep: [] for ep, *_ in spans}
    half_frame = 0.5 / fps
    seek_gap_s = 0.5
    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if stream.time_base is None:
                return _iter_video_sampled_av_sequential(video_path, spans, targets, fps, on_frame=on_frame)
            tb = float(stream.time_base)
            frame_iter = None
            cur_frame = None
            cur_t = -1e9
            seek_enabled = True
            last_seek_first_t: float | None = None

            def _next_frame():
                nonlocal cur_frame, cur_t
                assert frame_iter is not None
                fr = next(frame_iter, None)
                if fr is None:
                    cur_frame = None
                    return None
                if fr.pts is None:
                    raise RuntimeError("Frame missing PTS; fall back to sequential PyAV decode")
                cur_frame = fr
                cur_t = float(fr.pts * stream.time_base)
                return cur_frame

            for target_t, ep, rel_idx in target_list:
                need_seek = seek_enabled and (
                    (frame_iter is None and target_t > seek_gap_s)
                    or (frame_iter is not None and target_t - cur_t > seek_gap_s)
                )
                if need_seek:
                    seek_ts = int(max(0.0, target_t - 0.25 / fps) / tb)
                    container.seek(seek_ts, stream=stream, backward=True)
                    frame_iter = container.decode(stream)
                    cur_frame = None
                    if _next_frame() is None:
                        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps, on_frame=on_frame)
                    if cur_t > target_t + half_frame:
                        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps, on_frame=on_frame)
                    if last_seek_first_t is not None and cur_t <= last_seek_first_t + 1e-6:
                        seek_enabled = False
                    last_seek_first_t = cur_t
                elif frame_iter is None:
                    frame_iter = container.decode(stream)
                    _next_frame()

                while cur_frame is not None and cur_t < target_t - half_frame:
                    _next_frame()

                if cur_frame is None:
                    continue
                if cur_t <= target_t + half_frame:
                    rgb = cur_frame.to_ndarray(format="rgb24")
                    out[ep].append(on_frame(rgb, ep, rel_idx) if on_frame is not None else (rel_idx, rgb))
                else:
                    return _iter_video_sampled_av_sequential(video_path, spans, targets, fps, on_frame=on_frame)
        return out
    except Exception:
        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps, on_frame=on_frame)


__all__ = [
    "CAM_MAP",
    "CAM_ORDER",
    "DEPTH_MAX_MM",
    "DEPTH_SCALE_MM",
    "LEROBOT_CAM_MAP",
    "atomic_write_json",
    "camera_aliases",
    "coerce_ep_index",
    "depth_m_to_uint16_mm",
    "iter_video_sampled_av",
    "parse_excluded_episodes",
    "sha256_file",
    "sha256_tree",
    "valid_jpeg_bytes",
]
