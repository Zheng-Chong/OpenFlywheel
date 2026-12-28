#!/usr/bin/env python3
"""Cross-backend benchmark comparison suite for OpenFlywheel.

Compares simulation backends (``isaacsim``, ``isaaclab_newton``, ``mujoco``, ``genesis``)
across six dimensions:
  1. FPS (per-env physics FPS & headless camera render FPS)
  2. Throughput (total batched envs * FPS, cold build time, soft-reuse reset time)
  3. Memory / VRAM (peak PyTorch VRAM, nvidia-smi GPU MiB, host RSS MiB)
  4. Expert success rate (passed / valid episodes, 95% Wilson CI, unstable count)
  5. Grasp slip rate (fraction of grasps exceeding slip threshold, mean/max hold slip in mm, drops)
  6. Visual diff against baseline backend (RGB MAE / RMSE / PSNR / SSIM & Depth MAE / RMSE / overlap)

Supports two workflows:
  - ``--from-reports``: ingest existing JSON reports (native run JSON, ``genesis_5090_spike.py``
    ``spike_report.json``, ``eval_run.py`` ``result.json``, or ``collect.py`` quality JSON) and
    optional ``--frames-dir <backend>=<dir>`` camera dumps to produce JSON + Markdown matrices.
  - ``--run``: plan (``--dry-run``) or execute live per-backend subprocess benchmarks using each
    backend's ``BackendMeta`` (``default_sif``, ``uses_kit``, ``OFW_SIM_BACKEND``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import sim_backend  # noqa: E402

SCHEMA_VERSION = "ofw_backend_compare/v1"
DEFAULT_SLIP_THRESHOLD_MM = 5.0


@dataclass
class VisualDiffMetrics:
    """Pairwise RGB + Depth visual parity metrics between a reference and candidate backend."""

    reference_backend: str
    candidate_backend: str
    num_rgb_pairs: int = 0
    rgb_mae: float | None = None
    rgb_rmse: float | None = None
    rgb_psnr_db: float | None = None
    rgb_ssim: float | None = None
    num_depth_pairs: int = 0
    depth_mae_m: float | None = None
    depth_rmse_m: float | None = None
    depth_valid_overlap: float | None = None
    per_camera: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class BackendRunMetrics:
    """Unified benchmark record for one backend (at one ``n_envs`` and task configuration)."""

    backend: str
    solver: str
    task: str = "microbench"
    n_envs: int = 1
    label: str | None = None
    # FPS & throughput
    build_s: float | None = None
    soft_reuse_s: float | None = None
    physics_fps_per_env: float | None = None
    physics_total_fps: float | None = None
    render_fps: float | None = None
    # Memory / VRAM
    peak_torch_vram_mib: float | None = None
    nvidia_smi_used_mib: float | None = None
    rss_mib: float | None = None
    # Expert success
    episodes_run: int = 0
    episodes_passed: int = 0
    unstable_episodes: int = 0
    expert_success_rate: float | None = None
    wilson_ci_95: tuple[float, float] | None = None
    mean_episode_steps: float | None = None
    # Grasp slip
    grasp_attempts: int = 0
    slipped_grasps: int = 0
    dropped_grasps: int = 0
    slip_rate: float | None = None
    mean_hold_slip_mm: float | None = None
    max_hold_slip_mm: float | None = None
    # Provenance & notes
    source_path: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return self.label or f"{self.backend}@n{self.n_envs}"


@dataclass
class PairwiseComparison:
    """Delta metrics comparing one candidate run against the baseline run."""

    baseline_key: str
    candidate_key: str
    baseline_backend: str
    candidate_backend: str
    n_envs: int
    baseline_n_envs: int | None = None
    physics_speedup: float | None = None
    total_fps_speedup: float | None = None
    render_speedup: float | None = None
    vram_ratio: float | None = None
    success_rate_delta_pp: float | None = None
    slip_rate_delta_pp: float | None = None
    visual_diff: VisualDiffMetrics | None = None


@dataclass
class BenchmarkMatrixReport:
    schema: str
    timestamp: str
    baseline_backend: str
    runs: list[BackendRunMetrics]
    comparisons: list[PairwiseComparison]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_for_json(asdict(self))


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def wilson_interval_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (round(lo, 4), round(hi, 4))


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-episode dicts (``success``, ``unstable``, ``steps``) into success-rate stats."""
    total = len(episodes)
    unstable = sum(1 for ep in episodes if ep.get("unstable"))
    valid = [ep for ep in episodes if not ep.get("unstable")]
    passed = sum(1 for ep in valid if ep.get("success") or ep.get("accepted"))
    steps = [float(ep["steps"]) for ep in valid if ep.get("steps") is not None]
    sr = (passed / len(valid)) if valid else None
    ci = wilson_interval_95(passed, len(valid)) if valid else None
    return {
        "episodes_run": total,
        "episodes_passed": passed,
        "unstable_episodes": unstable,
        "expert_success_rate": round(sr, 4) if sr is not None else None,
        "wilson_ci_95": ci,
        "mean_episode_steps": round(float(np.mean(steps)), 2) if steps else None,
    }


def compute_slip_metrics(
    grasps: list[dict[str, Any]],
    *,
    slip_threshold_mm: float = DEFAULT_SLIP_THRESHOLD_MM,
) -> dict[str, Any]:
    """Compute grasp slip statistics from per-grasp dicts (``hold_slip_mm``, ``dropped``)."""
    if not grasps:
        return {
            "grasp_attempts": 0,
            "slipped_grasps": 0,
            "dropped_grasps": 0,
            "slip_rate": None,
            "mean_hold_slip_mm": None,
            "max_hold_slip_mm": None,
        }
    slips: list[float] = []
    slipped = 0
    dropped = 0
    for g in grasps:
        is_drop = bool(g.get("dropped", False))
        if is_drop:
            dropped += 1
        raw_slip = g.get("hold_slip_mm")
        if raw_slip is not None:
            val = float(raw_slip)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"invalid hold_slip_mm value: {raw_slip!r}")
            slips.append(val)
            if is_drop or val > slip_threshold_mm:
                slipped += 1
        elif is_drop:
            slipped += 1
    n = len(grasps)
    return {
        "grasp_attempts": n,
        "slipped_grasps": slipped,
        "dropped_grasps": dropped,
        "slip_rate": round(slipped / n, 4),
        "mean_hold_slip_mm": round(float(np.mean(slips)), 3) if slips else None,
        "max_hold_slip_mm": round(float(np.max(slips)), 3) if slips else None,
    }


def _normalize_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.size == 0:
        raise ValueError("image array is empty")
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected (H, W), (H, W, 3), or (H, W, 4) image, got shape {arr.shape}")
    out = arr.astype(np.float64)
    if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(out)) <= 1.0 + 1e-6:
        out = out * 255.0
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0)


def _resize_nearest(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    sh, sw = arr.shape[:2]
    if (sh, sw) == (th, tw):
        return arr
    yi = np.linspace(0, sh - 1, th).round().astype(np.int64)
    xi = np.linspace(0, sw - 1, tw).round().astype(np.int64)
    return arr[np.ix_(yi, xi)]


def _ssim_block(a: np.ndarray, b: np.ndarray, block: int = 8) -> float:
    """Pure-numpy windowed SSIM on a 2D [0, 255] luminance image."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    h, w = a.shape
    bh = max(1, min(block, h))
    bw = max(1, min(block, w))
    nh, nw = h // bh, w // bw
    if nh == 0 or nw == 0:
        mu_x, mu_y = float(a.mean()), float(b.mean())
        vx, vy = float(a.var()), float(b.var())
        cov = float(np.mean((a - mu_x) * (b - mu_y)))
        num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (vx + vy + c2)
        return float(num / den) if den > 0 else 1.0

    a_blk = a[: nh * bh, : nw * bw].reshape(nh, bh, nw, bw).transpose(0, 2, 1, 3).reshape(nh * nw, bh * bw)
    b_blk = b[: nh * bh, : nw * bw].reshape(nh, bh, nw, bw).transpose(0, 2, 1, 3).reshape(nh * nw, bh * bw)
    mu_x = a_blk.mean(axis=1)
    mu_y = b_blk.mean(axis=1)
    dx = a_blk - mu_x[:, None]
    dy = b_blk - mu_y[:, None]
    vx = np.mean(dx * dx, axis=1)
    vy = np.mean(dy * dy, axis=1)
    cov = np.mean(dx * dy, axis=1)
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (vx + vy + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_image_diff(
    ref_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    *,
    allow_resize: bool = False,
) -> dict[str, float]:
    """Compute RGB visual diff metrics (MAE, RMSE, PSNR dB, SSIM) between two images."""
    ref = _normalize_rgb(ref_rgb)
    cand = _normalize_rgb(cand_rgb)
    if ref.shape[:2] != cand.shape[:2]:
        if not allow_resize:
            raise ValueError(f"image shape mismatch: reference {ref.shape} vs candidate {cand.shape}")
        cand = _resize_nearest(cand, ref.shape[:2])
    diff = ref - cand
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    # BT.601 luminance for SSIM
    w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    ssim = _ssim_block(ref @ w, cand @ w)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "psnr_db": psnr if math.isinf(psnr) else round(psnr, 3),
        "ssim": round(ssim, 5),
    }


def compute_depth_diff(
    ref_depth: np.ndarray,
    cand_depth: np.ndarray,
    *,
    max_depth_m: float = 5.0,
    allow_resize: bool = False,
) -> dict[str, float | None]:
    """Compute depth parity metrics over mutually valid (finite, ``0 < d <= max_depth_m``) pixels."""
    ref = np.asarray(ref_depth, dtype=np.float64)
    cand = np.asarray(cand_depth, dtype=np.float64)
    if ref.ndim == 3 and ref.shape[-1] == 1:
        ref = ref[..., 0]
    if cand.ndim == 3 and cand.shape[-1] == 1:
        cand = cand[..., 0]
    if ref.size == 0 or cand.size == 0:
        raise ValueError("depth array is empty")
    if ref.shape != cand.shape:
        if not allow_resize:
            raise ValueError(f"depth shape mismatch: reference {ref.shape} vs candidate {cand.shape}")
        cand = _resize_nearest(cand, ref.shape[:2])
    ref_valid = np.isfinite(ref) & (ref > 0.0) & (ref <= max_depth_m)
    cand_valid = np.isfinite(cand) & (cand > 0.0) & (cand <= max_depth_m)
    union = ref_valid | cand_valid
    both = ref_valid & cand_valid
    overlap = float(both.sum() / union.sum()) if union.any() else 0.0
    if not both.any():
        return {"mae_m": None, "rmse_m": None, "valid_overlap": round(overlap, 4)}
    diff = ref[both] - cand[both]
    return {
        "mae_m": round(float(np.mean(np.abs(diff))), 5),
        "rmse_m": round(float(math.sqrt(float(np.mean(diff * diff)))), 5),
        "valid_overlap": round(overlap, 4),
    }


def _load_array_file(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(str(path))
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(f"Pillow is required to read image {path}; use .npy or install pillow.") from exc
    return np.asarray(Image.open(path))


def _decode_depth_array(arr: np.ndarray, *, source_path: Path) -> np.ndarray:
    """Decode depth from ``.npy`` (meters) or image files (8-bit ``[0, 3m]`` or 16-bit millimeter PNGs)."""
    out = np.asarray(arr)
    if out.ndim == 3 and out.shape[-1] >= 1:
        out = out[..., 0]
    if source_path.suffix.lower() == ".npy":
        return out.astype(np.float64)
    if out.dtype == np.uint8:
        return out.astype(np.float64) / 255.0 * 3.0
    if out.dtype == np.uint16 or np.issubdtype(out.dtype, np.integer):
        return out.astype(np.float64) / 1000.0
    return out.astype(np.float64)


def compare_frame_directories(
    ref_dir: str | Path,
    cand_dir: str | Path,
    *,
    reference_backend: str,
    candidate_backend: str,
    allow_resize: bool = True,
) -> VisualDiffMetrics:
    """Compare matching ``*.png`` / ``*.npy`` RGB and depth frames across two backend capture directories."""
    rdir, cdir = Path(ref_dir), Path(cand_dir)
    out = VisualDiffMetrics(reference_backend=reference_backend, candidate_backend=candidate_backend)
    if not rdir.is_dir() or not cdir.is_dir():
        return out

    rgb_maes, rgb_rmses, rgb_psnrs, rgb_ssims = [], [], [], []
    d_maes, d_rmses, d_overlaps = [], [], []

    ref_files = {p.name: p for p in sorted(rdir.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".npy")}
    for name, rpath in ref_files.items():
        cpath = cdir / name
        if not cpath.is_file():
            continue
        is_depth = "depth" in name.lower()
        r_arr = _load_array_file(rpath)
        c_arr = _load_array_file(cpath)
        if is_depth:
            r_arr = _decode_depth_array(r_arr, source_path=rpath)
            c_arr = _decode_depth_array(c_arr, source_path=cpath)
            metrics = compute_depth_diff(r_arr, c_arr, allow_resize=allow_resize)
            out.per_camera[name] = metrics
            out.num_depth_pairs += 1
            if metrics["mae_m"] is not None:
                d_maes.append(float(metrics["mae_m"]))
            if metrics["rmse_m"] is not None:
                d_rmses.append(float(metrics["rmse_m"]))
            if metrics["valid_overlap"] is not None:
                d_overlaps.append(float(metrics["valid_overlap"]))
        else:
            metrics = compute_image_diff(r_arr, c_arr, allow_resize=allow_resize)
            out.per_camera[name] = metrics
            out.num_rgb_pairs += 1
            rgb_maes.append(metrics["mae"])
            rgb_rmses.append(metrics["rmse"])
            if math.isfinite(metrics["psnr_db"]):
                rgb_psnrs.append(metrics["psnr_db"])
            rgb_ssims.append(metrics["ssim"])

    if rgb_maes:
        out.rgb_mae = round(float(np.mean(rgb_maes)), 4)
        out.rgb_rmse = round(float(np.mean(rgb_rmses)), 4)
        out.rgb_psnr_db = round(float(np.mean(rgb_psnrs)), 3) if rgb_psnrs else float("inf")
        out.rgb_ssim = round(float(np.mean(rgb_ssims)), 5)
    if d_overlaps:
        out.depth_valid_overlap = round(float(np.mean(d_overlaps)), 4)
    if d_maes:
        out.depth_mae_m = round(float(np.mean(d_maes)), 5)
        out.depth_rmse_m = round(float(np.mean(d_rmses)), 5)
    return out


def _is_eval_run_result(data: dict[str, Any]) -> bool:
    """Detect ``scripts/platform/eval_run.py`` ``result.json`` (which also has a top-level ``runs`` list)."""
    if not isinstance(data.get("runs"), list):
        return False
    if data.get("schema") == SCHEMA_VERSION:
        return False
    if "acceptance_mode" in data or "evaluated_at" in data or "weighted_success_rate" in data:
        return True
    runs = data["runs"]
    if runs and isinstance(runs[0], dict):
        first = runs[0]
        if "backend" not in first and any(k in first for k in ("accepted", "ci95", "rejected_at_start", "episodes")):
            return True
    return False


def _is_collect_sidecar(data: dict[str, Any]) -> bool:
    """Detect a single ``scripts/datagen/collect.py`` ``episode_XXXXXX.json`` sidecar."""
    if not isinstance(data, dict) or "accepted" not in data:
        return False
    if any(k in data for k in ("total", "episodes_run", "episodes", "physics_fps_per_env", "benchmarks")):
        return False
    return any(k in data for k in ("layout_id", "frames", "acceptance_version", "task_success", "reason"))


def load_reports_from_json(path: str | Path, *, default_backend: str | None = None) -> list[BackendRunMetrics]:
    """Ingest a JSON report or ``collect.py`` output directory into ``BackendRunMetrics`` records.

    Recognizes:
      1. Directory containing ``spike_report.json``, ``result.json``, ``matrix.json``, or ``episode_*.json`` sidecars
      2. ``scripts/platform/eval_run.py`` ``result.json`` (with top-level ``sim_backend`` + per-job ``runs``)
      3. Native ``backend_compare`` run JSON (single dict or ``{"runs": [...]}``)
      4. ``genesis_5090_spike.py`` ``spike_report.json`` (emits one record per ``n_envs`` entry)
      5. ``collect.py`` ``episode_*.json`` sidecar JSON (single file or directory)
      6. Flat evaluation summary JSON (``total``/``passed``/``episodes``)
    """
    p = Path(path)
    if p.is_dir():
        for fname in ("spike_report.json", "result.json", "matrix.json"):
            candidate = p / fname
            if candidate.is_file():
                return load_reports_from_json(candidate, default_backend=default_backend)
        sidecars = sorted(p.glob("episode_*.json"))
        if sidecars:
            return _from_collect_sidecars(sidecars, source_path=str(p), default_backend=default_backend)
        raise ValueError(f"No recognized benchmark report or episode_*.json sidecars found in directory {p}")

    data = json.loads(p.read_text(encoding="utf-8"))

    # Case 2: real eval_run.py result.json (must precede native {"runs": [...]} check!)
    if isinstance(data, dict) and _is_eval_run_result(data):
        return _from_eval_run_result(data, source_path=str(p), default_backend=default_backend)

    # Case 3a: BenchmarkMatrixReport or multi-run native bundle
    if isinstance(data, dict) and isinstance(data.get("runs"), list):
        return [_from_native_dict(item, source_path=str(p), default_backend=default_backend) for item in data["runs"]]

    # Case 4: genesis_5090_spike.py spike_report.json
    if isinstance(data, dict) and isinstance(data.get("benchmarks"), list) and "pinch_grasp_probe" in data:
        return _from_spike_report(data, source_path=str(p), backend=default_backend or sim_backend.GENESIS)

    # Case 5: single collect.py episode sidecar JSON
    if isinstance(data, dict) and _is_collect_sidecar(data):
        return _from_collect_sidecars([p], source_path=str(p), default_backend=default_backend)

    # Case 6: Flat eval summary JSON
    if isinstance(data, dict) and ("sim_backend" in data or "success_rate" in data or "passed" in data):
        if "physics_fps_per_env" not in data and "backend" not in data:
            return [_from_eval_result(data, source_path=str(p), default_backend=default_backend)]

    # Case 3b: Single native BackendRunMetrics dict
    if isinstance(data, dict) and ("backend" in data or "sim_backend" in data):
        return [_from_native_dict(data, source_path=str(p), default_backend=default_backend)]

    raise ValueError(f"Unrecognized benchmark report schema in {p}")


def _from_native_dict(
    item: dict[str, Any], *, source_path: str, default_backend: str | None = None
) -> BackendRunMetrics:
    backend = sim_backend.validate(
        str(item.get("backend") or item.get("sim_backend") or default_backend or sim_backend.ISAACSIM)
    )
    solver = str(item.get("solver") or item.get("sim_solver") or sim_backend.meta(backend).default_solver)
    valid_fields = {f.name for f in BackendRunMetrics.__dataclass_fields__.values()}
    kwargs = {k: v for k, v in item.items() if k in valid_fields}
    kwargs["backend"] = backend
    kwargs["solver"] = solver
    kwargs.setdefault("source_path", source_path)
    if isinstance(item.get("episodes"), list) and item["episodes"]:
        for k, v in summarize_episodes(item["episodes"]).items():
            kwargs.setdefault(k, v)
    if isinstance(item.get("grasps"), list) and item["grasps"]:
        for k, v in compute_slip_metrics(item["grasps"]).items():
            kwargs.setdefault(k, v)
    if kwargs.get("wilson_ci_95") is not None:
        ci = kwargs["wilson_ci_95"]
        kwargs["wilson_ci_95"] = (float(ci[0]), float(ci[1]))
    run = BackendRunMetrics(**kwargs)
    valid_n = max(0, run.episodes_run - run.unstable_episodes)
    if valid_n > 0:
        if run.expert_success_rate is None:
            run.expert_success_rate = round(run.episodes_passed / valid_n, 4)
        if run.wilson_ci_95 is None:
            run.wilson_ci_95 = wilson_interval_95(run.episodes_passed, valid_n)
    return run


def _from_eval_run_result(
    data: dict[str, Any], *, source_path: str, default_backend: str | None
) -> list[BackendRunMetrics]:
    """Ingest a ``scripts/platform/eval_run.py`` ``result.json`` preserving top-level ``sim_backend`` and timings."""
    backend = sim_backend.validate(str(data.get("sim_backend") or default_backend or sim_backend.ISAACSIM))
    solver = str(data.get("sim_solver") or sim_backend.meta(backend).default_solver)
    perf = data.get("performance") if isinstance(data.get("performance"), dict) else {}
    step_ms = perf.get("mean_sim_step_ms")
    render_ms = perf.get("mean_render_obs_ms")
    derived_phys_fps = round(1000.0 / float(step_ms), 2) if step_ms and float(step_ms) > 0 else None
    derived_render_fps = round(1000.0 / float(render_ms), 2) if render_ms and float(render_ms) > 0 else None

    raw_runs = data.get("runs") or []
    out: list[BackendRunMetrics] = []
    for entry in raw_runs:
        if not isinstance(entry, dict):
            continue
        valid_n = int(entry.get("episodes", 0) or 0)
        rejected = int(entry.get("rejected_at_start", 0) or 0)
        passed = int(entry.get("accepted", entry.get("task_success", 0)) or 0)
        sr = entry.get("success_rate")
        if sr is None and valid_n > 0:
            sr = round(passed / valid_n, 4)
        ci_raw = entry.get("ci95")
        ci = (
            (float(ci_raw[0]), float(ci_raw[1]))
            if isinstance(ci_raw, (list, tuple)) and len(ci_raw) == 2
            else (wilson_interval_95(passed, valid_n) if valid_n > 0 else None)
        )
        out.append(
            BackendRunMetrics(
                backend=backend,
                solver=solver,
                task=str(entry.get("task") or data.get("benchmark") or "eval"),
                n_envs=int(entry.get("n_envs", data.get("n_envs", 1))),
                physics_fps_per_env=entry.get("physics_fps_per_env") or derived_phys_fps,
                physics_total_fps=entry.get("physics_total_fps") or derived_phys_fps,
                render_fps=entry.get("render_fps") or derived_render_fps,
                episodes_run=valid_n + rejected,
                episodes_passed=passed,
                unstable_episodes=rejected,
                expert_success_rate=round(float(sr), 4) if sr is not None else None,
                wilson_ci_95=ci,
                source_path=source_path,
            )
        )
    if out:
        return out
    return [_from_eval_result(data, source_path=source_path, default_backend=default_backend)]


def _from_collect_sidecars(
    sidecars: list[Path], *, source_path: str, default_backend: str | None
) -> list[BackendRunMetrics]:
    """Aggregate one or more ``scripts/datagen/collect.py`` ``episode_*.json`` sidecars."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for sp in sidecars:
        rec = json.loads(sp.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            continue
        backend = sim_backend.validate(str(rec.get("sim_backend") or default_backend or sim_backend.ISAACSIM))
        solver = str(rec.get("sim_solver") or sim_backend.meta(backend).default_solver)
        task = str(rec.get("task") or "collect")
        groups.setdefault((backend, solver, task), []).append(rec)

    out: list[BackendRunMetrics] = []
    for (backend, solver, task), recs in groups.items():
        episodes = [
            {
                "accepted": bool(r.get("accepted", False)),
                "unstable": bool(r.get("unstable") or r.get("reason")),
                "steps": r.get("frames"),
            }
            for r in recs
        ]
        ep_stats = summarize_episodes(episodes)
        grasps: list[dict[str, Any]] = []
        for r in recs:
            if isinstance(r.get("grasps"), list):
                grasps.extend(r["grasps"])
            elif r.get("hold_slip_mm") is not None:
                grasps.append({"hold_slip_mm": r["hold_slip_mm"], "dropped": bool(r.get("dropped", False))})
        slip_stats = compute_slip_metrics(grasps)
        out.append(
            BackendRunMetrics(
                backend=backend,
                solver=solver,
                task=task,
                n_envs=1,
                source_path=source_path,
                **ep_stats,
                **slip_stats,
            )
        )
    return out


def _from_spike_report(data: dict[str, Any], *, source_path: str, backend: str) -> list[BackendRunMetrics]:
    backend = sim_backend.validate(backend)
    solver = sim_backend.meta(backend).default_solver
    pinch = data.get("pinch_grasp_probe") or {}
    pinch_grasps = []
    pinch_notes: list[str] = []
    lift_gain_mm = pinch.get("lift_gain_mm")
    if pinch.get("hold_slip_mm") is not None:
        if lift_gain_mm is not None and float(lift_gain_mm) < 5.0:
            pinch_notes.append(f"pinch probe did not lift block (lift_gain_mm={lift_gain_mm}); slip N/A")
        else:
            pinch_grasps.append(
                {
                    "hold_slip_mm": float(pinch["hold_slip_mm"]),
                    "dropped": bool(pinch.get("diverged", False)),
                }
            )
    slip_stats = compute_slip_metrics(pinch_grasps)
    runs: list[BackendRunMetrics] = []
    for entry in data.get("benchmarks") or []:
        n_envs = int(entry.get("n_envs", 1))
        smi = entry.get("nvidia_smi_after") or {}
        notes = list(pinch_notes) if n_envs == 1 else []
        if not entry.get("ok"):
            notes.append(f"failed: {entry.get('error', 'unknown')}")
        pd_probe = entry.get("robot_pd_probe") or {}
        if pd_probe.get("ran"):
            notes.append(f"pd_hold_err={pd_probe.get('max_hold_err_rad')}")
        runs.append(
            BackendRunMetrics(
                backend=backend,
                solver=solver,
                task="g1d_spike",
                n_envs=n_envs,
                build_s=entry.get("build_s"),
                physics_fps_per_env=entry.get("physics_fps_per_env"),
                physics_total_fps=entry.get("physics_total_fps"),
                render_fps=entry.get("render_3cam_fps"),
                peak_torch_vram_mib=entry.get("peak_torch_vram_mib"),
                nvidia_smi_used_mib=smi.get("memory_used_mib"),
                grasp_attempts=slip_stats["grasp_attempts"] if n_envs == 1 else 0,
                slipped_grasps=slip_stats["slipped_grasps"] if n_envs == 1 else 0,
                dropped_grasps=slip_stats["dropped_grasps"] if n_envs == 1 else 0,
                slip_rate=slip_stats["slip_rate"] if n_envs == 1 else None,
                mean_hold_slip_mm=slip_stats["mean_hold_slip_mm"] if n_envs == 1 else None,
                max_hold_slip_mm=slip_stats["max_hold_slip_mm"] if n_envs == 1 else None,
                source_path=source_path,
                notes=notes,
            )
        )
    return runs


def _from_eval_result(data: dict[str, Any], *, source_path: str, default_backend: str | None) -> BackendRunMetrics:
    backend = sim_backend.validate(str(data.get("sim_backend") or default_backend or sim_backend.ISAACSIM))
    solver = str(data.get("sim_solver") or sim_backend.meta(backend).default_solver)
    episodes = data.get("episodes")
    if isinstance(episodes, list) and episodes:
        ep_stats = summarize_episodes(episodes)
    else:
        total = int(data.get("total", data.get("episodes_run", 0)) or 0)
        passed = int(data.get("passed", data.get("accepted", data.get("episodes_passed", 0))) or 0)
        unstable = int(data.get("unstable_nums", data.get("unstable_episodes", 0)) or 0)
        valid_n = max(0, total - unstable)
        sr = data.get("success_rate")
        if sr is None and valid_n > 0:
            sr = passed / valid_n
        ep_stats = {
            "episodes_run": total,
            "episodes_passed": passed,
            "unstable_episodes": unstable,
            "expert_success_rate": round(float(sr), 4) if sr is not None else None,
            "wilson_ci_95": wilson_interval_95(passed, valid_n) if valid_n > 0 else None,
            "mean_episode_steps": data.get("mean_episode_steps"),
        }
    grasps = data.get("grasps") if isinstance(data.get("grasps"), list) else []
    slip_stats = compute_slip_metrics(grasps)
    return BackendRunMetrics(
        backend=backend,
        solver=solver,
        task=str(data.get("task") or data.get("benchmark") or "eval"),
        n_envs=int(data.get("n_envs", 1)),
        physics_fps_per_env=data.get("physics_fps_per_env"),
        physics_total_fps=data.get("physics_total_fps"),
        render_fps=data.get("render_fps"),
        peak_torch_vram_mib=data.get("peak_torch_vram_mib"),
        nvidia_smi_used_mib=data.get("nvidia_smi_used_mib"),
        rss_mib=data.get("rss_mib"),
        source_path=source_path,
        **ep_stats,
        **slip_stats,
    )


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return round(float(num) / float(den), 3)


def _effective_vram(run: BackendRunMetrics) -> float | None:
    if run.nvidia_smi_used_mib is not None:
        return float(run.nvidia_smi_used_mib)
    if run.peak_torch_vram_mib is not None:
        return float(run.peak_torch_vram_mib)
    return None


def compare_backend_runs(
    runs: list[BackendRunMetrics],
    *,
    baseline_backend: str = sim_backend.ISAACSIM,
    visual_diffs: dict[tuple[str, str], VisualDiffMetrics] | None = None,
) -> BenchmarkMatrixReport:
    """Build pairwise deltas against ``baseline_backend`` matched strictly within the same ``task``."""
    baseline_backend = sim_backend.validate(baseline_backend)
    visual_diffs = visual_diffs or {}
    warnings: list[str] = []

    baselines_by_slot: dict[tuple[str, int], BackendRunMetrics] = {}
    baselines_by_task: dict[str, BackendRunMetrics] = {}
    has_any_baseline = False
    for r in runs:
        if r.backend == baseline_backend:
            has_any_baseline = True
            baselines_by_slot[(r.task, r.n_envs)] = r
            if r.task not in baselines_by_task or r.n_envs == 1:
                baselines_by_task[r.task] = r

    if not has_any_baseline and runs:
        warnings.append(
            f"baseline backend {baseline_backend!r} not present in runs; pairwise speedup/delta rows skipped."
        )

    comparisons: list[PairwiseComparison] = []
    vdiff_attached: set[tuple[str, str]] = set()
    for r in runs:
        if r.backend == baseline_backend:
            continue
        base = baselines_by_slot.get((r.task, r.n_envs))
        if base is None:
            base = baselines_by_task.get(r.task)
            if base is None:
                if has_any_baseline:
                    warnings.append(
                        f"no {baseline_backend!r} baseline for task {r.task!r}; skipping pairwise delta for {r.key}."
                    )
                continue
            warnings.append(
                f"comparing {r.key} (n_envs={r.n_envs}) against {base.key} (n_envs={base.n_envs}) on task {r.task!r}."
            )
        sr_delta = (
            round((r.expert_success_rate - base.expert_success_rate) * 100.0, 2)
            if r.expert_success_rate is not None and base.expert_success_rate is not None
            else None
        )
        slip_delta = (
            round((r.slip_rate - base.slip_rate) * 100.0, 2)
            if r.slip_rate is not None and base.slip_rate is not None
            else None
        )
        pair_key = (base.backend, r.backend)
        vdiff = None
        if pair_key in visual_diffs and pair_key not in vdiff_attached and r.n_envs == base.n_envs:
            vdiff = visual_diffs[pair_key]
            vdiff_attached.add(pair_key)
        comparisons.append(
            PairwiseComparison(
                baseline_key=base.key,
                candidate_key=r.key,
                baseline_backend=base.backend,
                candidate_backend=r.backend,
                n_envs=r.n_envs,
                baseline_n_envs=base.n_envs,
                physics_speedup=_safe_ratio(r.physics_fps_per_env, base.physics_fps_per_env),
                total_fps_speedup=_safe_ratio(r.physics_total_fps, base.physics_total_fps),
                render_speedup=_safe_ratio(r.render_fps, base.render_fps),
                vram_ratio=_safe_ratio(_effective_vram(r), _effective_vram(base)),
                success_rate_delta_pp=sr_delta,
                slip_rate_delta_pp=slip_delta,
                visual_diff=vdiff,
            )
        )

    return BenchmarkMatrixReport(
        schema=SCHEMA_VERSION,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        baseline_backend=baseline_backend,
        runs=runs,
        comparisons=comparisons,
        warnings=warnings,
    )


def _fmt(val: Any, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        if math.isinf(val):
            return f"∞{suffix}"
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def render_markdown_report(report: BenchmarkMatrixReport) -> str:
    """Render a ``BenchmarkMatrixReport`` as a concise Markdown comparison report."""
    lines: list[str] = [
        "# Cross-Backend Benchmark Comparison Matrix",
        "",
        f"- Generated: `{report.timestamp}`",
        f"- Baseline backend: `{report.baseline_backend}`",
        f"- Total runs: `{len(report.runs)}`",
        "",
        "## 1. Per-Backend Metrics",
        "",
        (
            "| Run | Backend | Solver | Task | n_envs | Build (s) | Phys FPS/env | Total FPS | "
            "Render FPS | VRAM (MiB) | Expert SR (95% CI) | Slip Rate / Mean mm |"
        ),
        "| :-- | :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for r in report.runs:
        vram = _effective_vram(r)
        if r.expert_success_rate is not None:
            ci_txt = f" [{r.wilson_ci_95[0] * 100:.1f}%, {r.wilson_ci_95[1] * 100:.1f}%]" if r.wilson_ci_95 else ""
            valid_n = r.episodes_run - r.unstable_episodes
            count_txt = f" ({r.episodes_passed}/{valid_n})" if valid_n > 0 else ""
            sr_txt = f"{r.expert_success_rate * 100:.1f}%{count_txt}{ci_txt}"
        else:
            sr_txt = "—"
        if r.slip_rate is not None or r.mean_hold_slip_mm is not None:
            slip_pct = f"{r.slip_rate * 100:.1f}%" if r.slip_rate is not None else "—"
            slip_mm = f"{r.mean_hold_slip_mm:.2f} mm" if r.mean_hold_slip_mm is not None else "—"
            slip_txt = f"{slip_pct} / {slip_mm}"
        else:
            slip_txt = "—"
        lines.append(
            f"| `{r.key}` | `{r.backend}` | `{r.solver}` | `{r.task}` | {r.n_envs} | "
            f"{_fmt(r.build_s, digits=2)} | {_fmt(r.physics_fps_per_env)} | {_fmt(r.physics_total_fps)} | "
            f"{_fmt(r.render_fps)} | {_fmt(vram, digits=0)} | {sr_txt} | {slip_txt} |"
        )

    if report.comparisons:
        lines.extend(
            [
                "",
                f"## 2. Pairwise Deltas vs `{report.baseline_backend}`",
                "",
                (
                    "| Candidate | Baseline | n_envs | Phys Speedup | Total Speedup | Render Speedup | "
                    "VRAM Ratio | ΔSR (pp) | ΔSlip (pp) | RGB MAE / PSNR / SSIM | Depth MAE |"
                ),
                "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | :-- | --: |",
            ]
        )
        for c in report.comparisons:
            if c.visual_diff and c.visual_diff.num_rgb_pairs > 0:
                vd = c.visual_diff
                mae_s = _fmt(vd.rgb_mae, digits=2)
                psnr_s = _fmt(vd.rgb_psnr_db, " dB", digits=1)
                ssim_s = _fmt(vd.rgb_ssim, digits=4)
                rgb_txt = f"{mae_s} / {psnr_s} / {ssim_s}"
            else:
                rgb_txt = "—"
            depth_txt = (
                _fmt(c.visual_diff.depth_mae_m, " m", digits=4)
                if c.visual_diff and c.visual_diff.depth_mae_m is not None
                else "—"
            )
            envs_txt = (
                f"{c.n_envs} vs {c.baseline_n_envs}"
                if c.baseline_n_envs is not None and c.baseline_n_envs != c.n_envs
                else str(c.n_envs)
            )
            lines.append(
                f"| `{c.candidate_key}` | `{c.baseline_key}` | {envs_txt} | "
                f"{_fmt(c.physics_speedup, 'x', digits=2)} | {_fmt(c.total_fps_speedup, 'x', digits=2)} | "
                f"{_fmt(c.render_speedup, 'x', digits=2)} | {_fmt(c.vram_ratio, 'x', digits=2)} | "
                f"{_fmt(c.success_rate_delta_pp, ' pp', digits=2)} | {_fmt(c.slip_rate_delta_pp, ' pp', digits=2)} | "
                f"{rgb_txt} | {depth_txt} |"
            )

    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        for w in report.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def plan_benchmark_commands(
    backends: list[str],
    *,
    task: str,
    env_cfg: str,
    n_envs: int,
    episodes: int,
    seed: int,
    out_dir: Path,
    use_ofw_sim: bool = False,
) -> list[dict[str, Any]]:
    """Construct reproducible per-backend invocation plans honoring ``BackendMeta``."""
    plans: list[dict[str, Any]] = []
    for raw in backends:
        bname = sim_backend.validate(raw)
        meta = sim_backend.meta(bname)
        run_out = out_dir / bname
        env = {
            sim_backend.OFW_ENV_VAR: bname,
            sim_backend.ENV_VAR: bname,
            sim_backend.SOLVER_ENV_VAR: meta.default_solver,
        }
        if not meta.uses_kit:
            env["OFW_NO_KIT"] = "1"
            env["OFW_KIT_DIR"] = "none"
        if meta.default_sif:
            env["SIM_SIF"] = meta.default_sif

        cmd: list[str] = []
        python_bin = "python" if use_ofw_sim else sys.executable
        if use_ofw_sim:
            cmd.append("ofw-sim")
        if task == "g1d_spike" and bname == sim_backend.GENESIS:
            spike_script = (
                "scripts/prototypes/genesis_5090_spike.py"
                if use_ofw_sim
                else str(ROOT / "scripts" / "prototypes" / "genesis_5090_spike.py")
            )
            cmd.extend(
                [
                    python_bin,
                    spike_script,
                    "--envs",
                    str(n_envs),
                    "--out-dir",
                    str(run_out),
                ]
            )
            expected_report = run_out / "spike_report.json"
        else:
            collect_script = (
                "scripts/datagen/collect.py" if use_ofw_sim else str(ROOT / "scripts" / "datagen" / "collect.py")
            )
            layout_ids = ",".join(str(i) for i in range(max(0, int(episodes))))
            cmd.extend(
                [
                    python_bin,
                    collect_script,
                    "--task",
                    task,
                    "--env-cfg",
                    env_cfg,
                    "--sim-backend",
                    bname,
                    "--seed",
                    str(seed),
                    "--output",
                    str(run_out),
                ]
            )
            if layout_ids:
                cmd.extend(["--layout-ids", layout_ids])
            expected_report = run_out

        plans.append(
            {
                "backend": bname,
                "solver": meta.default_solver,
                "uses_kit": meta.uses_kit,
                "default_sif": meta.default_sif,
                "out_dir": str(run_out),
                "expected_report": str(expected_report),
                "env": env,
                "cmd": cmd,
            }
        )
    return plans


def execute_benchmark_plans(
    plans: list[dict[str, Any]],
    *,
    runner: Callable[[list[str], dict[str, str]], int] | None = None,
) -> list[BackendRunMetrics]:
    """Execute planned commands and ingest their emitted JSON reports."""
    runs: list[BackendRunMetrics] = []
    for plan in plans:
        out_dir = Path(plan["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **plan["env"]}
        t0 = time.perf_counter()
        if runner is not None:
            rc = runner(plan["cmd"], env)
        else:
            proc = subprocess.run(plan["cmd"], env=env, check=False)
            rc = proc.returncode
        elapsed = time.perf_counter() - t0
        rep_path = Path(plan["expected_report"])
        ingested: list[BackendRunMetrics] | None = None
        ingest_err: str | None = None
        if rc == 0 and rep_path.exists():
            try:
                ingested = load_reports_from_json(rep_path, default_backend=plan["backend"])
            except ValueError as exc:
                ingest_err = str(exc)
        if ingested:
            runs.extend(ingested)
        else:
            note = f"command exited rc={rc}; report_exists={rep_path.exists()}"
            if ingest_err:
                note = f"{note}; {ingest_err}"
            runs.append(
                BackendRunMetrics(
                    backend=plan["backend"],
                    solver=plan["solver"],
                    task="run",
                    build_s=round(elapsed, 2),
                    notes=[note],
                )
            )
    return runs


def _parse_frames_dirs(items: list[str]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--frames-dir expects '<backend>=<dir>', got {item!r}")
        bname, _, dpath = item.partition("=")
        mapping[sim_backend.validate(bname.strip())] = Path(dpath.strip())
    return mapping


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenFlywheel cross-backend benchmark comparison suite")
    parser.add_argument(
        "--from-reports",
        nargs="*",
        default=[],
        help="Ingest one or more JSON reports (native run JSON, spike_report.json, eval result.json).",
    )
    parser.add_argument(
        "--frames-dir",
        action="append",
        default=[],
        help="Optional camera frame directory per backend as '<backend>=<dir>' for RGB/Depth visual diff.",
    )
    parser.add_argument("--run", action="store_true", help="Plan or run live per-backend benchmark commands.")
    parser.add_argument("--dry-run", action="store_true", help="With --run, emit the planned commands without running.")
    parser.add_argument(
        "--backends",
        default="isaacsim,genesis",
        help=f"Comma-separated backends for --run (choices: {', '.join(sim_backend.BACKENDS)}).",
    )
    parser.add_argument("--baseline", default=sim_backend.ISAACSIM, choices=sim_backend.BACKENDS)
    parser.add_argument("--task", default="g1d_sort_blocks_by_color")
    parser.add_argument("--env-cfg", default="g1d")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--use-ofw-sim", action="store_true", help="Prefix planned commands with ofw-sim for 5090 Slurm."
    )
    parser.add_argument("--out-dir", default="backend_compare_out")
    parser.add_argument("--out-json", default=None, help="Output JSON matrix path (defaults to <out-dir>/matrix.json).")
    parser.add_argument("--out-md", default=None, help="Output Markdown matrix path (defaults to <out-dir>/matrix.md).")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[BackendRunMetrics] = []
    if args.from_reports:
        for rpath in args.from_reports:
            runs.extend(load_reports_from_json(rpath))

    if args.run:
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
        plans = plan_benchmark_commands(
            backends,
            task=args.task,
            env_cfg=args.env_cfg,
            n_envs=args.n_envs,
            episodes=args.episodes,
            seed=args.seed,
            out_dir=out_dir,
            use_ofw_sim=args.use_ofw_sim,
        )
        if args.dry_run:
            plan_path = out_dir / "plan.json"
            plan_path.write_text(json.dumps(plans, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(plans, indent=2, ensure_ascii=False))
            return 0
        runs.extend(execute_benchmark_plans(plans))

    if not runs:
        parser.error("Provide --from-reports <json...> or --run [--dry-run].")

    frame_dirs = _parse_frames_dirs(args.frames_dir)
    visual_diffs: dict[tuple[str, str], VisualDiffMetrics] = {}
    if args.baseline in frame_dirs:
        ref_dir = frame_dirs[args.baseline]
        for bname, cdir in frame_dirs.items():
            if bname == args.baseline:
                continue
            visual_diffs[(args.baseline, bname)] = compare_frame_directories(
                ref_dir,
                cdir,
                reference_backend=args.baseline,
                candidate_backend=bname,
            )

    matrix = compare_backend_runs(runs, baseline_backend=args.baseline, visual_diffs=visual_diffs)
    json_path = Path(args.out_json) if args.out_json else out_dir / "matrix.json"
    md_path = Path(args.out_md) if args.out_md else out_dir / "matrix.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(matrix.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(matrix)
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
