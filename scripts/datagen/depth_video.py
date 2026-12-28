"""Lossless 16-bit ``FFV1`` (``gray16le`` in Matroska ``.mkv``) depth video codec and LeRobot v3 integration.

Provides bit-exact ``uint16`` millimetre (``0..65535 mm``, ``0`` = invalid/out-of-range) video encoding and decoding
for both raw collection HDF5 files (``vision/<cam>/depths`` stored as a 1D ``uint8`` Matroska ``FFV1`` byte stream with
``attrs["encoding"] == "ffv1_mkv"``) and LeRobot v3.0 datasets (``videos/observation.depth.<cam>/chunk-*/file-*.mkv``).

Design invariants:
  - Pure Python stdlib at module import time; ``numpy``, ``av`` (PyAV), ``pyarrow``, and ``torch`` are imported lazily.
  - Dual codec backend: uses in-memory ``PyAV`` (``av``) when installed and automatically falls back to system
    ``ffmpeg`` / ``imageio_ffmpeg`` subprocess pipes when ``PyAV`` is absent (e.g. macOS dev shells or Isaac Sim
    ``kit/python``), producing 100% cross-compatible Matroska ``FFV1 gray16le`` streams.
  - Full backward compatibility: ``read_hdf5_depth_uint16`` transparently reads new ``ffv1_mkv`` HDF5 blobs, legacy 3D
    ``uint16`` (``mm``) arrays, and legacy 3D ``float32`` (``m``) arrays.
  - Safe LeRobot 0.4.4 integration: ``install_lerobot_depth_video_patch()`` intercepts ``LeRobotDataset`` and
    ``aggregate_datasets`` for ``.mkv`` / ``observation.depth.*`` streams so upstream ``torchvision`` 8-bit RGB24 video
    decoders never silently truncate the low 8 bits of 16-bit depth, returning ``(T, 1, H, W)`` ``torch.int16``
    bit-views (restored via ``.view(np.uint16)`` or ``decode_lerobot_depth_uint16``).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from scripts.datagen import _common

DEPTH_FEATURE_PREFIX = "observation.depth."
DEPTH_ENCODING_FFV1_MKV = "ffv1_mkv"
DEPTH_CODEC_FFV1 = "ffv1"
DEPTH_PIX_FMT_GRAY16LE = "gray16le"
DEPTH_CONTAINER_MKV = "mkv"
DEFAULT_DEPTH_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mkv"
DEFAULT_FFV1_GOP = 15
DEFAULT_FFV1_SLICES = 4
DEFAULT_DEPTH_VIDEO_FILE_SIZE_MB = 500.0
EBML_MAGIC = b"\x1a\x45\xdf\xa3"


def _find_ffmpeg_bin() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Neither PyAV ('av') nor 'ffmpeg' executable is available for FFV1 depth encoding") from exc


def _has_pyav_ffv1() -> bool:
    try:
        import av

        return "ffv1" in av.codecs_available
    except Exception:
        return False


def _ffv1_stream_options(height: int, width: int, *, gop: int = DEFAULT_FFV1_GOP, slices: int = DEFAULT_FFV1_SLICES):
    opts = {"g": str(max(1, int(gop)))}
    if min(int(height), int(width)) >= 16:
        opts.update({"level": "3", "context": "1", "slices": str(max(4, int(slices))), "slicecrc": "1"})
    else:
        opts.update({"level": "1", "context": "1"})
    return opts


def _as_contiguous_u16_3d(frames_u16: Any):
    import numpy as np

    arr = np.asarray(frames_u16)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) depth array, got shape {arr.shape}")
    if arr.dtype != np.uint16:
        raise ValueError(f"FFV1 depth encoder requires uint16 millimetres, got dtype {arr.dtype}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] <= 0:
        raise ValueError(f"Depth array dimensions must be positive, got {arr.shape}")
    return np.ascontiguousarray(arr, dtype="<u2")


def encode_depth_ffv1_mkv(
    frames_u16: Any,
    *,
    fps: int | float = 30,
    gop: int = DEFAULT_FFV1_GOP,
    slices: int = DEFAULT_FFV1_SLICES,
    prefer_pyav: bool = True,
) -> bytes:
    """Encode a ``(T, H, W)`` ``uint16`` depth array into a lossless ``FFV1 gray16le`` ``.mkv`` byte buffer."""
    arr = _as_contiguous_u16_3d(frames_u16)
    _, h, w = arr.shape
    fps_int = max(1, int(round(float(fps))))
    opts = _ffv1_stream_options(h, w, gop=gop, slices=slices)

    if prefer_pyav and _has_pyav_ffv1():
        import av

        buf = io.BytesIO()
        container = av.open(buf, mode="w", format="matroska")
        try:
            stream = container.add_stream(DEPTH_CODEC_FFV1, rate=fps_int)
            stream.width = int(w)
            stream.height = int(h)
            stream.pix_fmt = DEPTH_PIX_FMT_GRAY16LE
            stream.options = opts
            for frame_u16 in arr:
                vf = av.VideoFrame.from_ndarray(frame_u16, format=DEPTH_PIX_FMT_GRAY16LE)
                for packet in stream.encode(vf):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
        data = buf.getvalue()
        if not data.startswith(EBML_MAGIC):
            raise RuntimeError("PyAV FFV1 muxer produced invalid Matroska stream")
        return data

    ffmpeg_bin = _find_ffmpeg_bin()
    with tempfile.NamedTemporaryFile(suffix=".mkv", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            DEPTH_PIX_FMT_GRAY16LE,
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps_int),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            DEPTH_CODEC_FFV1,
        ]
        for k, v in opts.items():
            cmd.extend([f"-{k}", str(v)])
        cmd.extend(["-pix_fmt", DEPTH_PIX_FMT_GRAY16LE, "-f", "matroska", str(tmp_path)])
        proc = subprocess.run(cmd, input=arr.tobytes(), capture_output=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg FFV1 gray16le encode failed (rc={proc.returncode}): {err}")
        data = tmp_path.read_bytes()
        if not data.startswith(EBML_MAGIC):
            raise RuntimeError("ffmpeg FFV1 encode produced invalid Matroska header")
        return data
    finally:
        tmp_path.unlink(missing_ok=True)


def write_depth_ffv1_mkv(
    output_path: Path | str,
    frames_u16: Any,
    *,
    fps: int | float = 30,
    gop: int = DEFAULT_FFV1_GOP,
    slices: int = DEFAULT_FFV1_SLICES,
) -> Path:
    """Atomically write ``(T, H, W)`` ``uint16`` depth frames to ``output_path`` as ``FFV1 gray16le`` ``.mkv``."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    blob = encode_depth_ffv1_mkv(frames_u16, fps=fps, gop=gop, slices=slices)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def _probe_mkv_hw_ffprobe(mkv_path: Path, ffmpeg_bin: str) -> tuple[int, int, float]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        cand = Path(ffmpeg_bin).with_name("ffprobe")
        if cand.is_file():
            ffprobe_bin = str(cand)
    if ffprobe_bin:
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            str(mkv_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        info = json.loads(proc.stdout.decode("utf-8"))
        st = info["streams"][0]
        rate_str = str(st.get("r_frame_rate") or "30/1")
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            fps = float(num) / max(float(den), 1e-6)
        else:
            fps = float(rate_str)
        return int(st["height"]), int(st["width"]), fps
    raise RuntimeError("ffprobe not found alongside ffmpeg for rawvideo geometry probing")


def decode_depth_ffv1_mkv(
    source: bytes | bytearray | memoryview | Path | str,
    *,
    frame_indices: list[int] | tuple[int, ...] | None = None,
    timestamps: list[float] | tuple[float, ...] | None = None,
    tolerance_s: float = 0.05,
    expected_hw: tuple[int, int] | None = None,
    fps_hint: float | None = None,
    prefer_pyav: bool = True,
):
    """Decode all or selected frames from an ``FFV1 gray16le`` ``.mkv`` stream into ``(N, H, W)`` ``uint16``."""
    import numpy as np

    if prefer_pyav and _has_pyav_ffv1():
        import av

        inp: Any = str(source) if isinstance(source, Path | str) else io.BytesIO(bytes(source))
        with av.open(inp, mode="r") as container:
            stream = container.streams.video[0]
            fps_val = float(stream.average_rate or stream.guessed_rate or fps_hint or 30.0)
            tb = float(stream.time_base) if stream.time_base is not None else (1.0 / fps_val)

            if frame_indices is None and timestamps is None:
                frames = [
                    np.asarray(fr.to_ndarray(format=DEPTH_PIX_FMT_GRAY16LE), dtype=np.uint16)
                    for fr in container.decode(stream)
                ]
                if not frames:
                    raise ValueError("FFV1 depth stream contains 0 frames")
                return np.stack(frames, axis=0)

            if frame_indices is not None:
                idx_list = [int(i) for i in frame_indices]
                if not idx_list:
                    h = int(stream.height)
                    w = int(stream.width)
                    return np.zeros((0, h, w), dtype=np.uint16)
                wanted = set(idx_list)
                max_idx = max(wanted)
                min_idx = min(wanted)
                # Seek near min_idx if far into a long stream and stream has time_base
                if min_idx >= 30 and stream.time_base is not None:
                    target_pts = int(max(0.0, (min_idx - 2) / fps_val) / tb)
                    try:
                        container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                    except Exception:
                        pass
                decoded_by_idx: dict[int, np.ndarray] = {}
                seq_i = 0
                for fr in container.decode(stream):
                    if fr.pts is not None and stream.time_base is not None:
                        cur_idx = int(round(float(fr.pts) * tb * fps_val))
                    else:
                        cur_idx = seq_i
                    seq_i += 1
                    if cur_idx in wanted:
                        decoded_by_idx[cur_idx] = np.asarray(
                            fr.to_ndarray(format=DEPTH_PIX_FMT_GRAY16LE), dtype=np.uint16
                        )
                    if cur_idx >= max_idx and len(decoded_by_idx) == len(wanted):
                        break
                if len(decoded_by_idx) != len(wanted):
                    # Fallback full sequential index scan in case container PTS offset differed
                    inp2: Any = str(source) if isinstance(source, Path | str) else io.BytesIO(bytes(source))
                    decoded_by_idx.clear()
                    with av.open(inp2, mode="r") as c2:
                        for idx_pos, fr in enumerate(c2.decode(video=0)):
                            if idx_pos in wanted:
                                decoded_by_idx[idx_pos] = np.asarray(
                                    fr.to_ndarray(format=DEPTH_PIX_FMT_GRAY16LE), dtype=np.uint16
                                )
                            if idx_pos >= max_idx:
                                break
                missing = [i for i in idx_list if i not in decoded_by_idx]
                if missing:
                    raise IndexError(f"Requested depth frame indices {missing} out of range")
                return np.stack([decoded_by_idx[i] for i in idx_list], axis=0)

            # Timestamp-based query (LeRobotDataset.__getitem__ / streaming verify)
            ts_list = [float(t) for t in (timestamps or ())]
            if not ts_list:
                return np.zeros((0, int(stream.height), int(stream.width)), dtype=np.uint16)
            min_ts = min(ts_list)
            max_ts = max(ts_list)
            if min_ts > 1.0 and stream.time_base is not None:
                try:
                    container.seek(int(max(0.0, min_ts - 0.1) / tb), stream=stream, backward=True, any_frame=False)
                except Exception:
                    pass
            loaded_pts: list[float] = []
            loaded_frames: list[np.ndarray] = []
            seq_i = 0
            for fr in container.decode(stream):
                pts_s = (
                    float(fr.pts) * tb if (fr.pts is not None and stream.time_base is not None) else (seq_i / fps_val)
                )
                seq_i += 1
                if pts_s >= min_ts - max(tolerance_s, 2.0 / fps_val):
                    loaded_pts.append(pts_s)
                    loaded_frames.append(np.asarray(fr.to_ndarray(format=DEPTH_PIX_FMT_GRAY16LE), dtype=np.uint16))
                if pts_s > max_ts + max(tolerance_s, 1.0 / fps_val) and loaded_frames:
                    break
            if not loaded_frames:
                inp2 = str(source) if isinstance(source, Path | str) else io.BytesIO(bytes(source))
                with av.open(inp2, mode="r") as c2:
                    s2 = c2.streams.video[0]
                    tb2 = float(s2.time_base) if s2.time_base is not None else (1.0 / fps_val)
                    for idx_pos, fr in enumerate(c2.decode(s2)):
                        pts_s = float(fr.pts) * tb2 if fr.pts is not None else (idx_pos / fps_val)
                        loaded_pts.append(pts_s)
                        loaded_frames.append(np.asarray(fr.to_ndarray(format=DEPTH_PIX_FMT_GRAY16LE), dtype=np.uint16))
            pts_arr = np.asarray(loaded_pts, dtype=np.float64)
            chosen_frames: list[np.ndarray] = []
            tol = max(float(tolerance_s), 0.55 / max(fps_val, 1.0))
            for q_ts in ts_list:
                diffs = np.abs(pts_arr - q_ts)
                best_i = int(np.argmin(diffs))
                if diffs[best_i] > tol + 1e-5:
                    raise ValueError(
                        f"Depth video timestamp {q_ts:.4f}s out of tolerance {tol:.4f}s "
                        f"(closest={pts_arr[best_i]:.4f}s)"
                    )
                chosen_frames.append(loaded_frames[best_i])
            return np.stack(chosen_frames, axis=0)

    # Subprocess ffmpeg fallback
    ffmpeg_bin = _find_ffmpeg_bin()
    cleanup_tmp: Path | None = None
    if isinstance(source, Path | str):
        mkv_path = Path(source)
    else:
        with tempfile.NamedTemporaryFile(suffix=".mkv", delete=False) as tmp:
            tmp.write(bytes(source))
            cleanup_tmp = Path(tmp.name)
        mkv_path = cleanup_tmp
    try:
        if expected_hw is not None:
            h, w = int(expected_hw[0]), int(expected_hw[1])
            fps_val = float(fps_hint or 30.0)
        else:
            h, w, fps_val = _probe_mkv_hw_ffprobe(mkv_path, ffmpeg_bin)
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(mkv_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            DEPTH_PIX_FMT_GRAY16LE,
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg FFV1 gray16le decode failed (rc={proc.returncode}): {err}")
        raw = proc.stdout
        frame_bytes = h * w * 2
        if frame_bytes <= 0 or len(raw) % frame_bytes != 0:
            raise ValueError(f"Decoded rawvideo length {len(raw)} is not a multiple of {h}x{w}x2")
        all_frames = np.frombuffer(raw, dtype="<u2").reshape(-1, h, w).astype(np.uint16, copy=True)
        if frame_indices is not None:
            return all_frames[list(frame_indices)]
        if timestamps is not None:
            pts_arr = np.arange(len(all_frames), dtype=np.float64) / max(fps_val, 1.0)
            tol = max(float(tolerance_s), 0.55 / max(fps_val, 1.0))
            out_idxs = []
            for q_ts in timestamps:
                diffs = np.abs(pts_arr - float(q_ts))
                bi = int(np.argmin(diffs))
                if diffs[bi] > tol + 1e-5:
                    raise ValueError(f"Depth video timestamp {q_ts:.4f}s out of tolerance {tol:.4f}s")
                out_idxs.append(bi)
            return all_frames[out_idxs]
        return all_frames
    finally:
        if cleanup_tmp is not None:
            cleanup_tmp.unlink(missing_ok=True)


def concatenate_ffv1_mkv_files(
    input_video_paths: list[Path | str],
    output_video_path: Path | str,
    *,
    overwrite: bool = True,
) -> Path:
    """Losslessly concatenate multiple ``FFV1 gray16le`` ``.mkv`` files via stream copy (zero re-encoding)."""
    out_path = Path(output_video_path)
    if out_path.exists() and not overwrite:
        return out_path
    if not input_video_paths:
        raise FileNotFoundError("No input FFV1 .mkv video paths provided")
    resolved_inputs = [Path(p).resolve() for p in input_video_paths]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ffconcat", delete=False, encoding="utf-8") as cf:
        cf.write("ffconcat version 1.0\n")
        for p in resolved_inputs:
            escaped = str(p).replace("'", "'\\''")
            cf.write(f"file '{escaped}'\n")
        concat_list_path = Path(cf.name)

    with tempfile.NamedTemporaryFile(suffix=".mkv", dir=out_path.parent, delete=False) as tf:
        tmp_out = Path(tf.name)

    try:
        if _has_pyav_ffv1():
            import av

            in_c = av.open(str(concat_list_path), mode="r", format="concat", options={"safe": "0"})
            out_c = av.open(str(tmp_out), mode="w", format="matroska")
            try:
                in_s = in_c.streams.video[0]
                out_s = out_c.add_stream_from_template(template=in_s, opaque=True)
                out_s.time_base = in_s.time_base
                for pkt in in_c.demux(in_s):
                    if pkt.dts is None:
                        continue
                    pkt.stream = out_s
                    out_c.mux(pkt)
            finally:
                in_c.close()
                out_c.close()
        else:
            ffmpeg_bin = _find_ffmpeg_bin()
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c",
                "copy",
                "-f",
                "matroska",
                str(tmp_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, check=False)
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg mkv concat failed (rc={proc.returncode}): {err}")
        os.replace(tmp_out, out_path)
        return out_path
    finally:
        concat_list_path.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Raw HDF5 Depth Dataset Helpers (FFV1 .mkv 1D uint8 blob + legacy 3D arrays)
# ---------------------------------------------------------------------------


def is_ffv1_hdf5_depth_dataset(ds: Any) -> bool:
    """Return True when HDF5 dataset ``ds`` stores an ``FFV1 gray16le`` Matroska video stream."""
    enc = str(ds.attrs.get("encoding") or "").strip().lower()
    if enc == DEPTH_ENCODING_FFV1_MKV:
        return True
    return (
        getattr(ds, "ndim", 0) == 1
        and getattr(ds, "dtype", None) == "uint8"
        and str(ds.attrs.get("codec") or "") == DEPTH_CODEC_FFV1
    )


def write_hdf5_depth_dataset(
    h5file: Any,
    cam: str,
    raw_depths: Any,
    expected_frames: int,
    *,
    fps: int | float = 30,
    gop: int = DEFAULT_FFV1_GOP,
):
    """Quantize (if float metres) and write ``vision/<cam>/depths`` as a lossless ``FFV1 gray16le`` ``.mkv`` blob."""
    import numpy as np

    raw = np.asarray(raw_depths)
    if raw.ndim != 3 or raw.shape[0] != expected_frames:
        raise ValueError(f"{cam} depths must be ({expected_frames}, H, W), got {raw.shape}")
    u16 = _common.depth_m_to_uint16_mm(raw)
    mkv_bytes = encode_depth_ffv1_mkv(u16, fps=fps, gop=gop)
    blob = np.frombuffer(mkv_bytes, dtype=np.uint8)
    ds = h5file.create_dataset(f"vision/{cam}/depths", data=blob)
    ds.attrs["encoding"] = DEPTH_ENCODING_FFV1_MKV
    ds.attrs["codec"] = DEPTH_CODEC_FFV1
    ds.attrs["pix_fmt"] = DEPTH_PIX_FMT_GRAY16LE
    ds.attrs["container"] = "matroska"
    ds.attrs["unit"] = "mm"
    ds.attrs["depth_scale"] = 1.0 / _common.DEPTH_SCALE_MM
    ds.attrs["frames"] = int(expected_frames)
    ds.attrs["height"] = int(u16.shape[1])
    ds.attrs["width"] = int(u16.shape[2])
    ds.attrs["shape_thw"] = np.asarray([int(expected_frames), int(u16.shape[1]), int(u16.shape[2])], dtype=np.int64)
    ds.attrs["fps"] = max(1, int(round(float(fps))))
    ds.attrs["source"] = "distance_to_image_plane"
    return ds


def inspect_hdf5_depth_dataset(ds: Any, *, path: Any = "", key: str = "depths") -> dict[str, Any]:
    """Validate and inspect metadata of ``vision/<cam>/depths`` (both new ``ffv1_mkv`` and legacy 3D arrays)."""
    import numpy as np

    if is_ffv1_hdf5_depth_dataset(ds):
        if ds.ndim != 1 or ds.dtype != np.uint8:
            raise ValueError(
                f"{path} {key}: ffv1_mkv depth dataset must be 1D uint8, got shape={ds.shape} dtype={ds.dtype}"
            )
        if len(ds) < 32 or bytes(ds[:4]) != EBML_MAGIC:
            raise ValueError(f"{path} {key}: truncated or invalid Matroska EBML header in ffv1_mkv depth dataset")
        unit = ds.attrs.get("unit")
        if unit != "mm":
            raise ValueError(f"{path} {key}: ffv1_mkv depth must have unit 'mm', got {unit!r}")
        scale = float(ds.attrs.get("depth_scale", 0.0))
        if not np.isclose(scale, 1.0 / _common.DEPTH_SCALE_MM):
            raise ValueError(f"{path} {key}: ffv1_mkv depth_scale must be 0.001, got {scale!r}")
        if ds.attrs.get("codec") != DEPTH_CODEC_FFV1 or ds.attrs.get("pix_fmt") != DEPTH_PIX_FMT_GRAY16LE:
            raise ValueError(
                f"{path} {key}: expected codec='ffv1' pix_fmt='gray16le', got "
                f"codec={ds.attrs.get('codec')!r} pix_fmt={ds.attrs.get('pix_fmt')!r}"
            )
        frames = int(ds.attrs.get("frames", 0))
        h = int(ds.attrs.get("height", 0))
        w = int(ds.attrs.get("width", 0))
        if frames <= 0 or h <= 0 or w <= 0:
            shape_thw = ds.attrs.get("shape_thw")
            if shape_thw is not None and len(shape_thw) == 3:
                frames, h, w = int(shape_thw[0]), int(shape_thw[1]), int(shape_thw[2])
        if frames <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"{path} {key}: invalid ffv1_mkv dimensions frames={frames}, hw=({h}, {w})")
        return {
            "encoding": DEPTH_ENCODING_FFV1_MKV,
            "frames": frames,
            "shape_hw": (h, w),
            "unit": "mm",
            "dtype": "uint16",
            "fps": float(ds.attrs.get("fps", 30.0)),
        }

    if ds.ndim != 3:
        raise ValueError(f"{path} {key}: expected 3D depth dataset or 1D ffv1_mkv stream, got shape {ds.shape}")
    unit = ds.attrs.get("unit")
    if ds.dtype == np.uint16:
        if unit != "mm":
            raise ValueError(f"{path} {key}: uint16 depth must have unit 'mm', got {unit!r}")
        dtype_name = "uint16"
    elif ds.dtype == np.float32:
        if unit != "m":
            raise ValueError(f"{path} {key}: float32 depth must have unit 'm', got {unit!r}")
        dtype_name = "float32"
    else:
        raise ValueError(f"{path} {key}: expected uint16 (mm) or float32 (m) dtype, got {ds.dtype}")
    return {
        "encoding": "raw_array",
        "frames": int(ds.shape[0]),
        "shape_hw": (int(ds.shape[1]), int(ds.shape[2])),
        "unit": str(unit),
        "dtype": dtype_name,
        "fps": 30.0,
    }


def _resize_depth_nearest(mm, target_hw: tuple[int, int] | None):
    if target_hw is None:
        return mm
    th, tw = int(target_hw[0]), int(target_hw[1])
    if mm.shape[-2:] == (th, tw):
        return mm
    import numpy as np
    from PIL import Image

    resample = getattr(getattr(Image, "Resampling", Image), "NEAREST")
    if mm.ndim == 2:
        return np.asarray(Image.fromarray(mm).resize((tw, th), resample=resample), dtype=np.uint16)
    return np.stack(
        [np.asarray(Image.fromarray(frame).resize((tw, th), resample=resample), dtype=np.uint16) for frame in mm],
        axis=0,
    )


def read_hdf5_depth_uint16(
    ds: Any,
    *,
    indices: list[int] | tuple[int, ...] | None = None,
    target_hw: tuple[int, int] | None = None,
):
    """Read all or selected ``indices`` from HDF5 ``vision/<cam>/depths`` (``ffv1_mkv`` or 3D) as ``uint16`` mm."""
    import numpy as np

    if is_ffv1_hdf5_depth_dataset(ds):
        meta = inspect_hdf5_depth_dataset(ds)
        blob = bytes(ds[()])
        arr = decode_depth_ffv1_mkv(
            blob,
            frame_indices=list(indices) if indices is not None else None,
            expected_hw=meta["shape_hw"],
            fps_hint=meta["fps"],
        )
        return _resize_depth_nearest(arr, target_hw)

    unit = ds.attrs.get("unit")
    if indices is not None:
        idx_list = [int(i) for i in indices]
        # h5py fancy indexing requires strictly increasing unique indices; deduplicate/reorder safely if needed
        uniq_sorted = sorted(set(idx_list))
        sub = np.asarray(ds[uniq_sorted])
        if uniq_sorted != idx_list:
            pos = {u: i for i, u in enumerate(uniq_sorted)}
            sub = sub[[pos[i] for i in idx_list]]
        raw = sub
    else:
        raw = np.asarray(ds[()])
    if unit == "mm":
        if raw.dtype != np.uint16:
            raise ValueError(f"Depth dataset with unit 'mm' must be uint16, got {raw.dtype}")
        mm = np.array(raw, dtype=np.uint16, copy=True)
    elif unit == "m":
        if not np.issubdtype(raw.dtype, np.floating):
            raise ValueError(f"Depth dataset with unit 'm' must be floating, got {raw.dtype}")
        mm = _common.depth_m_to_uint16_mm(raw)
    else:
        mm = _common.depth_m_to_uint16_mm(raw)
    return _resize_depth_nearest(mm, target_hw)


# ---------------------------------------------------------------------------
# LeRobot v3 FFV1 Depth Chapter Writer & Metadata Injection
# ---------------------------------------------------------------------------


def build_depth_video_feature(height: int, width: int, *, fps: int | float = 30) -> dict[str, Any]:
    """Return the canonical LeRobot v3 feature schema dictionary for one ``FFV1 gray16le`` depth camera."""
    return {
        "dtype": "video",
        "shape": (1, int(height), int(width)),
        "names": ["channels", "height", "width"],
        "info": {
            "video.fps": float(fps),
            "video.height": int(height),
            "video.width": int(width),
            "video.channels": 1,
            "video.codec": DEPTH_CODEC_FFV1,
            "video.pix_fmt": DEPTH_PIX_FMT_GRAY16LE,
            "video.is_depth_map": True,
            "has_audio": False,
            "unit": "mm",
            "depth_scale": 1.0 / _common.DEPTH_SCALE_MM,
            "container": DEPTH_CONTAINER_MKV,
        },
    }


def is_depth_video_key(vid_key: str, feature: dict[str, Any] | None = None) -> bool:
    if str(vid_key).startswith(DEPTH_FEATURE_PREFIX):
        return True
    if isinstance(feature, dict):
        info = feature.get("info")
        if isinstance(info, dict) and (info.get("video.codec") == DEPTH_CODEC_FFV1 or info.get("video.is_depth_map")):
            return True
    return False


class Ffv1DepthChapterWriter:
    """Write per-camera LeRobot v3 ``FFV1 gray16le`` ``.mkv`` chapters and inject episode/info/stats metadata."""

    def __init__(
        self,
        dataset_root: Path | str,
        depth_lr_cameras: list[str] | tuple[str, ...],
        *,
        fps: int | float,
        height: int,
        width: int,
        max_file_size_mb: float = DEFAULT_DEPTH_VIDEO_FILE_SIZE_MB,
        chunk_size: int = 1000,
        gop: int = DEFAULT_FFV1_GOP,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.depth_keys = [
            c if str(c).startswith(DEPTH_FEATURE_PREFIX) else f"{DEPTH_FEATURE_PREFIX}{c}" for c in depth_lr_cameras
        ]
        self.lr_to_dkey = {
            str(c).removeprefix(DEPTH_FEATURE_PREFIX): (
                c if str(c).startswith(DEPTH_FEATURE_PREFIX) else f"{DEPTH_FEATURE_PREFIX}{c}"
            )
            for c in depth_lr_cameras
        }
        self.fps = float(fps)
        self.height = int(height)
        self.width = int(width)
        self.max_file_bytes = max(1, int(float(max_file_size_mb) * 1024 * 1024))
        self.chunk_size = max(1, int(chunk_size))
        self.gop = int(gop)

        self._chapter_state: dict[str, dict[str, Any]] = {
            dkey: {"chunk_index": 0, "file_index": 0, "frames_in_file": 0} for dkey in self.depth_keys
        }
        self._ep_records: dict[str, list[dict[str, Any]]] = {dkey: [] for dkey in self.depth_keys}
        self._stats_acc: dict[str, dict[str, float]] = {
            dkey: {"count": 0.0, "sum": 0.0, "sum_sq": 0.0, "min": float("inf"), "max": float("-inf")}
            for dkey in self.depth_keys
        }

    def _mkv_path(self, dkey: str, chunk_idx: int, file_idx: int) -> Path:
        rel = DEFAULT_DEPTH_VIDEO_PATH.format(video_key=dkey, chunk_index=chunk_idx, file_index=file_idx)
        return self.dataset_root / rel

    def add_episode(self, depths_by_lr_cam: dict[str, Any], num_frames: int) -> None:
        """Encode and append one episode's ``(num_frames, H, W)`` ``uint16`` depth streams across all depth cameras."""
        import numpy as np

        n = int(num_frames)
        for lr_cam, dkey in self.lr_to_dkey.items():
            if lr_cam in depths_by_lr_cam:
                arr = np.asarray(depths_by_lr_cam[lr_cam], dtype=np.uint16)[:n]
            elif dkey in depths_by_lr_cam:
                arr = np.asarray(depths_by_lr_cam[dkey], dtype=np.uint16)[:n]
            else:
                raise KeyError(f"Missing depth stream for {lr_cam!r} ({dkey})")
            if arr.shape != (n, self.height, self.width):
                raise ValueError(f"{dkey}: expected shape {(n, self.height, self.width)}, got {arr.shape}")

            ep_mkv = encode_depth_ffv1_mkv(arr, fps=self.fps, gop=self.gop)
            st = self._chapter_state[dkey]
            c_idx, f_idx = int(st["chunk_index"]), int(st["file_index"])
            cur_path = self._mkv_path(dkey, c_idx, f_idx)

            if cur_path.is_file() and (cur_path.stat().st_size + len(ep_mkv) >= self.max_file_bytes):
                f_idx += 1
                if f_idx >= self.chunk_size:
                    c_idx += 1
                    f_idx = 0
                st["chunk_index"] = c_idx
                st["file_index"] = f_idx
                st["frames_in_file"] = 0
                cur_path = self._mkv_path(dkey, c_idx, f_idx)

            from_ts = float(st["frames_in_file"]) / self.fps
            to_ts = float(st["frames_in_file"] + n) / self.fps

            if not cur_path.is_file():
                cur_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cur_path.with_name(f".{cur_path.name}.{os.getpid()}.tmp")
                tmp.write_bytes(ep_mkv)
                os.replace(tmp, cur_path)
            else:
                with tempfile.NamedTemporaryFile(suffix=".mkv", dir=cur_path.parent, delete=False) as tf:
                    ep_tmp = Path(tf.name)
                    tf.write(ep_mkv)
                try:
                    concatenate_ffv1_mkv_files([cur_path, ep_tmp], cur_path, overwrite=True)
                finally:
                    ep_tmp.unlink(missing_ok=True)

            st["frames_in_file"] += n
            self._ep_records[dkey].append(
                {
                    "chunk_index": c_idx,
                    "file_index": f_idx,
                    "from_timestamp": from_ts,
                    "to_timestamp": to_ts,
                }
            )

            acc = self._stats_acc[dkey]
            arr_f = arr.astype(np.float64)
            acc["count"] += float(arr_f.size)
            acc["sum"] += float(arr_f.sum())
            acc["sum_sq"] += float(np.square(arr_f).sum())
            acc["min"] = min(acc["min"], float(arr_f.min()))
            acc["max"] = max(acc["max"], float(arr_f.max()))

    def finalize_metadata(self) -> None:
        """Inject depth video features, ``depth_video_path``, episode pointers, and stats into ``meta/``."""
        if not self.depth_keys:
            return
        num_eps = len(self._ep_records[self.depth_keys[0]])
        if num_eps == 0:
            return

        # 1. Update meta/info.json
        info_path = self.dataset_root / "meta" / "info.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            feats = info.setdefault("features", {})
            for dkey in self.depth_keys:
                feats[dkey] = build_depth_video_feature(self.height, self.width, fps=self.fps)
                feats[dkey]["shape"] = list(feats[dkey]["shape"])
            info["depth_video_path"] = DEFAULT_DEPTH_VIDEO_PATH
            _common.atomic_write_json(info_path, info, indent=4, ensure_ascii=False)

        # 2. Update meta/episodes/chunk-*/file-*.parquet with videos/observation.depth.<cam>/* columns
        ep_dir = self.dataset_root / "meta" / "episodes"
        if ep_dir.is_dir():
            import pyarrow as pa
            import pyarrow.parquet as pq

            for pq_path in sorted(ep_dir.rglob("*.parquet")):
                table = pq.read_table(pq_path)
                ep_indices = [int(x) for x in table.column("episode_index").to_pylist()]
                for dkey in self.depth_keys:
                    recs = self._ep_records[dkey]
                    cols_to_set = {
                        f"videos/{dkey}/chunk_index": pa.array(
                            [recs[i]["chunk_index"] for i in ep_indices], type=pa.int64()
                        ),
                        f"videos/{dkey}/file_index": pa.array(
                            [recs[i]["file_index"] for i in ep_indices], type=pa.int64()
                        ),
                        f"videos/{dkey}/from_timestamp": pa.array(
                            [recs[i]["from_timestamp"] for i in ep_indices], type=pa.float64()
                        ),
                        f"videos/{dkey}/to_timestamp": pa.array(
                            [recs[i]["to_timestamp"] for i in ep_indices], type=pa.float64()
                        ),
                    }
                    for col_name, col_arr in cols_to_set.items():
                        existing_idx = table.schema.get_field_index(col_name)
                        if existing_idx >= 0:
                            table = table.set_column(existing_idx, col_name, col_arr)
                        else:
                            table = table.append_column(col_name, col_arr)
                tmp_pq = pq_path.with_name(f".{pq_path.name}.{os.getpid()}.tmp")
                pq.write_table(table, tmp_pq)
                os.replace(tmp_pq, pq_path)

        # 3. Update meta/stats.json
        stats_path = self.dataset_root / "meta" / "stats.json"
        if stats_path.is_file():
            import math

            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            for dkey in self.depth_keys:
                acc = self._stats_acc[dkey]
                cnt = max(1.0, acc["count"])
                mean = acc["sum"] / cnt
                var = max(0.0, acc["sum_sq"] / cnt - mean * mean)
                std = math.sqrt(var)
                stats[dkey] = {
                    "min": [[[acc["min"]]]],
                    "max": [[[acc["max"]]]],
                    "mean": [[[mean]]],
                    "std": [[[std]]],
                    "count": [num_eps],
                }
            _common.atomic_write_json(stats_path, stats, indent=4, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Safe LeRobot 0.4.4 PyAV 16-bit Decoder & Multi-Shard Aggregation Patch
# ---------------------------------------------------------------------------

_LEROBOT_DEPTH_PATCHED = False


def resolve_lerobot_video_relpath(
    info: dict[str, Any], vid_key: str, chunk_idx: int, file_idx: int, root: Path | None = None
) -> Path:
    """Resolve the relative video file path (``.mkv`` for FFV1 depth, ``.mp4`` for RGB) inside a LeRobot v3 dataset."""
    feats = info.get("features") if isinstance(info, dict) else None
    feat = feats.get(vid_key) if isinstance(feats, dict) else None
    if is_depth_video_key(vid_key, feat):
        tmpl = (info.get("depth_video_path") if isinstance(info, dict) else None) or DEFAULT_DEPTH_VIDEO_PATH
        mkv_rel = Path(tmpl.format(video_key=vid_key, chunk_index=int(chunk_idx), file_index=int(file_idx)))
        if mkv_rel.suffix.lower() != ".mkv":
            mkv_rel = mkv_rel.with_suffix(".mkv")
        if root is None or (Path(root) / mkv_rel).exists():
            return mkv_rel
        # Fallback if a custom mp4 path existed
        v_tmpl = (info.get("video_path") if isinstance(info, dict) else None) or DEFAULT_DEPTH_VIDEO_PATH
        alt_rel = Path(v_tmpl.format(video_key=vid_key, chunk_index=int(chunk_idx), file_index=int(file_idx)))
        return alt_rel if (Path(root) / alt_rel).exists() else mkv_rel

    v_tmpl = (
        info.get("video_path") if isinstance(info, dict) else None
    ) or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    return Path(v_tmpl.format(video_key=vid_key, chunk_index=int(chunk_idx), file_index=int(file_idx)))


def install_lerobot_depth_video_patch() -> bool:
    """Patch ``lerobot.datasets`` in-memory so ``LeRobotDataset`` and ``aggregate_datasets`` handle FFV1 ``.mkv`` depth.

    Prevents upstream ``torchvision.io.VideoReader`` from silently converting 16-bit grayscale ``gray16le`` depth videos
    into 8-bit RGB24 tensors. Returns ``True`` if ``lerobot`` was present and patched, ``False`` if ``lerobot`` is not
    installed in the current Python environment.
    """
    global _LEROBOT_DEPTH_PATCHED
    if _LEROBOT_DEPTH_PATCHED:
        return True
    try:
        from lerobot.datasets import aggregate as lr_agg, lerobot_dataset as lr_ds, video_utils as lr_vu
    except ImportError:
        return False

    # 1. Patch LeRobotDatasetMetadata.get_video_file_path -> .mkv for FFV1 depth features
    meta_cls = lr_ds.LeRobotDatasetMetadata
    if not getattr(meta_cls, "_ofw_orig_get_video_file_path", None):
        orig_gvfp = meta_cls.get_video_file_path
        meta_cls._ofw_orig_get_video_file_path = orig_gvfp

        def _get_video_file_path_with_depth_mkv(self, ep_index: int, vid_key: str) -> Path:
            p = orig_gvfp(self, ep_index, vid_key)
            feat = (self.features or {}).get(vid_key)
            if is_depth_video_key(vid_key, feat):
                mkv_p = p.with_suffix(".mkv")
                root = getattr(self, "root", None)
                if root is None or (Path(root) / mkv_p).exists() or not (Path(root) / p).exists():
                    return mkv_p
            return p

        meta_cls.get_video_file_path = _get_video_file_path_with_depth_mkv

    # 2. Patch decode_video_frames -> lossless 16-bit PyAV/FFmpeg gray16le -> (T, 1, H, W) torch.int16 bit-view
    if not getattr(lr_vu, "_ofw_orig_decode_video_frames", None):
        orig_decode = lr_vu.decode_video_frames
        lr_vu._ofw_orig_decode_video_frames = orig_decode

        def _decode_video_frames_with_ffv1_depth(
            video_path: Path | str,
            timestamps: list[float],
            tolerance_s: float,
            backend: str | None = None,
        ):
            vp_str = Path(video_path).as_posix()
            if (
                vp_str.lower().endswith(".mkv")
                or f"/{DEPTH_FEATURE_PREFIX}" in vp_str
                or vp_str.startswith(f"videos/{DEPTH_FEATURE_PREFIX}")
            ):
                import numpy as np
                import torch

                p = Path(video_path)
                if not p.exists() and p.with_suffix(".mkv").exists():
                    p = p.with_suffix(".mkv")
                u16 = decode_depth_ffv1_mkv(p, timestamps=list(timestamps), tolerance_s=float(tolerance_s))
                as_i16 = np.ascontiguousarray(u16).view(np.int16)[:, None, :, :]
                return torch.from_numpy(as_i16.copy())
            try:
                return orig_decode(video_path, timestamps, tolerance_s, backend=backend)
            except RuntimeError as exc:
                if backend in (None, "torchcodec") and "libtorchcodec" in str(exc):
                    return orig_decode(video_path, timestamps, tolerance_s, backend="pyav")
                raise

        lr_vu.decode_video_frames = _decode_video_frames_with_ffv1_depth
        lr_ds.decode_video_frames = _decode_video_frames_with_ffv1_depth

    # 3. Patch concatenate_video_files -> stream-copy Matroska .mkv when inputs/outputs are FFV1 .mkv
    if not getattr(lr_vu, "_ofw_orig_concatenate_video_files", None):
        orig_concat = lr_vu.concatenate_video_files
        lr_vu._ofw_orig_concatenate_video_files = orig_concat

        def _concat_with_ffv1_mkv(
            input_video_paths: list[Path | str], output_video_path: Path | str, overwrite: bool = True
        ):
            out_p = Path(output_video_path)
            if out_p.suffix.lower() == ".mkv" or any(Path(x).suffix.lower() == ".mkv" for x in input_video_paths):
                return concatenate_ffv1_mkv_files(input_video_paths, out_p, overwrite=overwrite)
            return orig_concat(input_video_paths, out_p, overwrite=overwrite)

        lr_vu.concatenate_video_files = _concat_with_ffv1_mkv
        lr_ds.concatenate_video_files = _concat_with_ffv1_mkv
        lr_agg.concatenate_video_files = _concat_with_ffv1_mkv

    # 4. Patch aggregate.aggregate_videos & finalize_aggregation so multi-shard depth .mkv chapters merge cleanly
    if not getattr(lr_agg, "_ofw_orig_aggregate_videos", None):
        orig_agg_videos = lr_agg.aggregate_videos
        orig_fin_agg = lr_agg.finalize_aggregation
        lr_agg._ofw_orig_aggregate_videos = orig_agg_videos
        lr_agg._ofw_orig_finalize_aggregation = orig_fin_agg

        def _aggregate_videos_with_depth_mkv(src_meta, dst_meta, videos_idx, video_files_size_in_mb, chunk_size):
            rgb_idx = {k: v for k, v in videos_idx.items() if not is_depth_video_key(k, src_meta.features.get(k))}
            depth_idx = {k: v for k, v in videos_idx.items() if is_depth_video_key(k, src_meta.features.get(k))}
            if rgb_idx:
                updated_rgb = orig_agg_videos(src_meta, dst_meta, rgb_idx, video_files_size_in_mb, chunk_size)
                videos_idx.update(updated_rgb)
            if not depth_idx:
                return videos_idx

            for key, video_idx in depth_idx.items():
                video_idx["episode_duration"] = 0
                video_idx["src_to_offset"] = {}
                video_idx["src_to_dst"] = {}
                dst_file_durations = video_idx.setdefault("dst_file_durations", {})
                unique_pairs = sorted(
                    {
                        (int(c), int(f))
                        for c, f in zip(
                            src_meta.episodes[f"videos/{key}/chunk_index"],
                            src_meta.episodes[f"videos/{key}/file_index"],
                            strict=False,
                        )
                    }
                )
                chunk_idx = int(video_idx["chunk"])
                file_idx = int(video_idx["file"])
                for sc, sf in unique_pairs:
                    src_path = src_meta.root / resolve_lerobot_video_relpath(
                        src_meta.info, key, sc, sf, root=src_meta.root
                    )
                    dst_path = dst_meta.root / DEFAULT_DEPTH_VIDEO_PATH.format(
                        video_key=key, chunk_index=chunk_idx, file_index=file_idx
                    )
                    src_duration = lr_vu.get_video_duration_in_s(src_path)
                    dst_key = (chunk_idx, file_idx)
                    if not dst_path.exists():
                        video_idx["src_to_offset"][(sc, sf)] = 0
                        video_idx["src_to_dst"][(sc, sf)] = dst_key
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(str(src_path), str(dst_path))
                        dst_file_durations[dst_key] = src_duration
                        video_idx["episode_duration"] += src_duration
                        continue
                    src_mb = src_path.stat().st_size / (1024 * 1024)
                    dst_mb = dst_path.stat().st_size / (1024 * 1024)
                    if dst_mb + src_mb >= float(video_files_size_in_mb):
                        chunk_idx, file_idx = lr_agg.update_chunk_file_indices(chunk_idx, file_idx, chunk_size)
                        dst_key = (chunk_idx, file_idx)
                        video_idx["src_to_offset"][(sc, sf)] = 0
                        video_idx["src_to_dst"][(sc, sf)] = dst_key
                        dst_path = dst_meta.root / DEFAULT_DEPTH_VIDEO_PATH.format(
                            video_key=key, chunk_index=chunk_idx, file_index=file_idx
                        )
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(str(src_path), str(dst_path))
                        dst_file_durations[dst_key] = src_duration
                    else:
                        cur_dur = dst_file_durations.get(dst_key, 0)
                        video_idx["src_to_offset"][(sc, sf)] = cur_dur
                        video_idx["src_to_dst"][(sc, sf)] = dst_key
                        concatenate_ffv1_mkv_files([dst_path, src_path], dst_path, overwrite=True)
                        dst_file_durations[dst_key] = cur_dur + src_duration
                    video_idx["episode_duration"] += src_duration
                video_idx["chunk"] = chunk_idx
                video_idx["file"] = file_idx
            return videos_idx

        def _finalize_aggregation_with_depth_mkv(aggr_meta, all_metadata):
            if all_metadata and any(
                is_depth_video_key(k, ft) for k, ft in (aggr_meta.info.get("features") or {}).items()
            ):
                aggr_meta.info["depth_video_path"] = DEFAULT_DEPTH_VIDEO_PATH
                src_feats = all_metadata[0].info.get("features") or {}
                for k, ft in (aggr_meta.info.get("features") or {}).items():
                    if is_depth_video_key(k, ft) and "info" not in ft and isinstance(src_feats.get(k), dict):
                        if "info" in src_feats[k]:
                            ft["info"] = dict(src_feats[k]["info"])
            return orig_fin_agg(aggr_meta, all_metadata)

        lr_agg.aggregate_videos = _aggregate_videos_with_depth_mkv
        lr_agg.finalize_aggregation = _finalize_aggregation_with_depth_mkv

    _LEROBOT_DEPTH_PATCHED = True
    return True
