"""Offline imaging quality scanning, threshold auditing, and filtering for G1-D datasets (LeRobot v3 and raw HDF5).

Screens episodes for five visual degradation modes caused by aggressive camera/lighting randomization or render faults,
using visually calibrated compound thresholds derived from 57 released X-Anything datasets (131,256 episodes):

1. Overexposure / whiteout (`overexposed`): compound RGB highlight clipping (`w250 = mean(R>=250 & G>=250 & B>=250)`),
   tabletop ROI whiteout (`roi_w250` over `[25%..90% H, 15%..85% W]`), luma mean (`y_mean`), and luma std (`y_std`).
   Clean bright matte white laminate desks (e.g. `g1d_shenzhen_lab`) pass while washed-out whiteouts are caught:
   - `standard` preset (default):
     `(w250 >= 0.65 & roi_w250 >= 0.75 & y_mean >= 235)` OR `(w250 >= 0.55 & y_mean >= 245 & y_std <= 25)`
     OR `(w250 >= 0.80)`
   - `conservative` preset (blind-only):
     `(w250 >= 0.80 & y_mean >= 242)` OR `(w250 >= 0.90)`
2. Dimmed whiteout (`dimmed_whiteout`): catches Isaac Sim pre-clip (`RGB=255`) followed by `imaging.perturb()`
   `brightness < 1.0`, where `w250 == 0` yet 80-85% of the frame is a flat clipped grey plateau:
   - `standard`: `luma_p99 >= 180 & ceil_clip_6 >= 0.80 & luma_std <= 15 & sobel_mean <= 7`
   - `conservative`: `luma_p99 >= 180 & ceil_clip_6 >= 0.85 & luma_std <= 13 & sobel_mean <= 6`
3. Underexposure / blackout (`underexposed`): crushed shadow/black clipping (`Y <= 16`) or near-black mean luma.
4. Dynamic-range collapse (`low_contrast`): collapsed `p95 - p5` luma span or flat luma std.
5. Severe blur (`blurry`): low noise-subtracted 2x2-scale Laplacian variance (`sharpness`), which stays monotonic with
   Gaussian defocus even when i.i.d. pixel noise is added after blur (as in `env/observation_manager/imaging.py`) and
   after JPEG / video compression. Optional contrast-normalized sharpness (`sharpness_norm`) is also computed.

Wrist-safe defaults:
- By default (`cameras=None`), scans `cam_high` / `cam_head` (achieving >99.99% overexposure recall on X-Anything
  without 3x video decode overhead or wrist-in-drawer false positives). Pass `--imaging-cameras all` to inspect all
  RGB cameras; even then, `wrist_safe=True` skips `underexposed` and `low_contrast` on wrist cameras (override via
  `--no-wrist-safe`).

Standalone scan of an exported LeRobot v3 dataset (interoperable with OpenWAM `meta/excluded_episodes.json` and
`twitch.py`):
    python scripts/datagen/imaging_quality.py --lerobot /path/to/dataset --parquet-prefilter \\
        --out imaging_excluded.json --excluded-manifest /path/to/dataset/meta/excluded_episodes.json

Standalone scan of raw HDF5 collection runs with boundary-sample export for visual threshold verification:
    python scripts/datagen/imaging_quality.py --raw output/datagen/my_run/raw \\
        --out imaging_excluded.json --export-samples /tmp/imaging_review
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import html
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np

# BT.601 luma weights matching env/observation_manager/imaging.py
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_MAD_GAUSS_SCALE = 0.67448975  # Phi^{-1}(0.75)

# Pixel-level clip bounds on full-range 8-bit values [0, 255]
WHITE_LEVEL = 250.0
WHITE_LUMA = WHITE_LEVEL  # backwards-compatible alias
BLACK_LUMA = 16.0
CEIL_CLIP_MARGIN = 6.0

# Tabletop ROI bounds for compound whiteout rule: [25%..90% H, 15%..85% W]
ROI_Y_START = 0.25
ROI_Y_END = 0.90
ROI_X_START = 0.15
ROI_X_END = 0.85

# Sentinel distinguishing "caller omitted argument (use preset default)" from explicit `None` ("disable check")
_UNSET: Any = object()

DEFAULT_PRESET = "standard"

# Compound whiteout clauses (OR across clauses; AND within each clause), combined with standalone max_white_clip
STANDARD_WHITEOUT_RULES: tuple[dict[str, float], ...] = (
    {"min_white_clip": 0.65, "min_roi_white_clip": 0.75, "min_luma_mean": 235.0},
    {"min_white_clip": 0.55, "min_luma_mean": 245.0, "max_luma_std": 25.0},
)
CONSERVATIVE_WHITEOUT_RULES: tuple[dict[str, float], ...] = ({"min_white_clip": 0.80, "min_luma_mean": 242.0},)

# Visually calibrated preset definitions
PRESETS: dict[str, dict[str, Any]] = {
    "standard": {
        "whiteout_rules": STANDARD_WHITEOUT_RULES,
        "max_white_clip": 0.80,
        "max_luma_mean": None,
        "dimmed_min_p99": 180.0,
        "dimmed_min_ceil_clip": 0.80,
        "dimmed_max_luma_std": 15.0,
        "dimmed_max_sobel": 7.0,
        "max_black_clip": 0.80,
        "min_luma_mean": 20.0,
        "min_dynamic_range": 16.0,
        "min_luma_std": 6.0,
        "min_sharpness": 15.0,
        "min_sharpness_norm": None,
    },
    "conservative": {
        "whiteout_rules": CONSERVATIVE_WHITEOUT_RULES,
        "max_white_clip": 0.90,
        "max_luma_mean": None,
        "dimmed_min_p99": 180.0,
        "dimmed_min_ceil_clip": 0.85,
        "dimmed_max_luma_std": 13.0,
        "dimmed_max_sobel": 6.0,
        "max_black_clip": 0.90,
        "min_luma_mean": 15.0,
        "min_dynamic_range": 12.0,
        "min_luma_std": 4.0,
        "min_sharpness": 8.0,
        "min_sharpness_norm": None,
    },
}

# Standard-preset default constants (exported for callers & tests)
DEFAULT_WHITEOUT_RULES = PRESETS[DEFAULT_PRESET]["whiteout_rules"]
DEFAULT_MAX_WHITE_CLIP: float = PRESETS[DEFAULT_PRESET]["max_white_clip"]
DEFAULT_MAX_LUMA_MEAN: float | None = PRESETS[DEFAULT_PRESET]["max_luma_mean"]
DEFAULT_DIMMED_MIN_P99: float = PRESETS[DEFAULT_PRESET]["dimmed_min_p99"]
DEFAULT_DIMMED_MIN_CEIL_CLIP: float = PRESETS[DEFAULT_PRESET]["dimmed_min_ceil_clip"]
DEFAULT_DIMMED_MAX_LUMA_STD: float = PRESETS[DEFAULT_PRESET]["dimmed_max_luma_std"]
DEFAULT_DIMMED_MAX_SOBEL: float = PRESETS[DEFAULT_PRESET]["dimmed_max_sobel"]
DEFAULT_MAX_BLACK_CLIP: float = PRESETS[DEFAULT_PRESET]["max_black_clip"]
DEFAULT_MIN_LUMA_MEAN: float = PRESETS[DEFAULT_PRESET]["min_luma_mean"]
DEFAULT_MIN_DYNAMIC_RANGE: float = PRESETS[DEFAULT_PRESET]["min_dynamic_range"]
DEFAULT_MIN_LUMA_STD: float = PRESETS[DEFAULT_PRESET]["min_luma_std"]
DEFAULT_MIN_SHARPNESS: float = PRESETS[DEFAULT_PRESET]["min_sharpness"]
DEFAULT_MIN_SHARPNESS_NORM: float | None = PRESETS[DEFAULT_PRESET]["min_sharpness_norm"]
DEFAULT_MIN_BAD_FRAME_RATIO = 0.5  # fraction of sampled frames in a camera required to flag that camera
DEFAULT_FRAMES_PER_EPISODE = 5  # uniformly spaced frames sampled per episode (0 = all frames)
DEFAULT_CAMERA_MODE = "any"  # "any" (flag if any checked camera fails) or "all" (every checked camera fails)
DEFAULT_WRIST_SAFE = True  # suppress wrist underexposure/low_contrast false positives (drawers/cabinets)

# Parquet pre-filter thresholds (normalized [0, 1] BT.601 luma from LeRobot meta/episodes stats)
PARQUET_PREFILTER_Q90_MIN = 0.94
PARQUET_PREFILTER_DIMMED_MEAN_MIN = 0.70
PARQUET_PREFILTER_DIMMED_SPAN_MAX = 0.15
PARQUET_PREFILTER_Q50_MAX = 0.10

# Canonical OpenWAM LeRobot v3 exclusion manifest path relative to dataset root
OPENWAM_EXCLUDED_RELPATH = Path("meta/excluded_episodes.json")

_WHITEOUT_RULE_KEYS = frozenset({"min_white_clip", "min_roi_white_clip", "min_luma_mean", "max_luma_std"})
_WRIST_SAFE_SKIP_KINDS = frozenset({"underexposed", "low_contrast"})

DEFECT_KINDS = ("overexposed", "dimmed_whiteout", "underexposed", "low_contrast", "blurry")
REASON_KINDS = (
    ("dimmed_whiteout", "dimmed_whiteout"),
    ("overexposed", "overexposed"),
    ("underexposed", "underexposed"),
    ("low_contrast", "low_contrast"),
    ("blurry", "blurry"),
    ("decode_error", "decode_error"),
)

_DISTRIBUTION_PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def _normalize_whiteout_rules(rules: Any) -> list[dict[str, float]]:
    if rules is None:
        return []
    if not isinstance(rules, list | tuple):
        raise ValueError(f"whiteout_rules must be a sequence of rule dicts or None, got {type(rules).__name__}")
    out: list[dict[str, float]] = []
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict) or not rule:
            raise ValueError(f"whiteout_rules[{idx}] must be a non-empty dict, got {rule!r}")
        unknown = set(rule) - _WHITEOUT_RULE_KEYS
        if unknown:
            raise ValueError(f"Unknown keys in whiteout_rules[{idx}]: {sorted(unknown)}")
        clean: dict[str, float] = {}
        for k, v in sorted(rule.items()):
            if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(float(v)):
                raise ValueError(f"whiteout_rules[{idx}][{k!r}] must be a finite number, got {v!r}")
            fv = float(v)
            if k in ("min_white_clip", "min_roi_white_clip") and not (0.0 <= fv <= 1.0):
                raise ValueError(f"whiteout_rules[{idx}][{k!r}] must be in [0, 1], got {fv}")
            if k == "min_luma_mean" and not (0.0 <= fv <= 255.0):
                raise ValueError(f"whiteout_rules[{idx}][{k!r}] must be in [0, 255], got {fv}")
            if k == "max_luma_std" and fv < 0.0:
                raise ValueError(f"whiteout_rules[{idx}][{k!r}] must be >= 0, got {fv}")
            clean[k] = fv
        out.append(clean)
    return out


def resolve_thresholds(
    *,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
) -> dict[str, Any]:
    """Resolve a preset plus any explicit threshold overrides into a validated, JSON-serializable threshold dict."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown imaging preset {preset!r}; expected one of {sorted(PRESETS)}")
    base = PRESETS[preset]

    eff_max_white = base["max_white_clip"] if max_white_clip is _UNSET else max_white_clip
    eff_max_luma = base["max_luma_mean"] if max_luma_mean is _UNSET else max_luma_mean
    if whiteout_rules is _UNSET:
        # Explicitly disabling `max_white_clip=None` also clears default compound whiteout clauses so
        # `--max-white-clip none` cleanly disables overexposure (unless `--max-luma-mean` is set).
        eff_rules = [] if (max_white_clip is not _UNSET and eff_max_white is None) else base["whiteout_rules"]
    else:
        eff_rules = whiteout_rules

    resolved = {
        "preset": preset,
        "whiteout_rules": _normalize_whiteout_rules(eff_rules),
        "max_white_clip": eff_max_white,
        "max_luma_mean": eff_max_luma,
        "dimmed_min_p99": base["dimmed_min_p99"] if dimmed_min_p99 is _UNSET else dimmed_min_p99,
        "dimmed_min_ceil_clip": (
            base["dimmed_min_ceil_clip"] if dimmed_min_ceil_clip is _UNSET else dimmed_min_ceil_clip
        ),
        "dimmed_max_luma_std": base["dimmed_max_luma_std"] if dimmed_max_luma_std is _UNSET else dimmed_max_luma_std,
        "dimmed_max_sobel": base["dimmed_max_sobel"] if dimmed_max_sobel is _UNSET else dimmed_max_sobel,
        "max_black_clip": base["max_black_clip"] if max_black_clip is _UNSET else max_black_clip,
        "min_luma_mean": base["min_luma_mean"] if min_luma_mean is _UNSET else min_luma_mean,
        "min_dynamic_range": base["min_dynamic_range"] if min_dynamic_range is _UNSET else min_dynamic_range,
        "min_luma_std": base["min_luma_std"] if min_luma_std is _UNSET else min_luma_std,
        "min_sharpness": base["min_sharpness"] if min_sharpness is _UNSET else min_sharpness,
        "min_sharpness_norm": base["min_sharpness_norm"] if min_sharpness_norm is _UNSET else min_sharpness_norm,
    }
    _validate_resolved_thresholds(resolved)
    return resolved


def _validate_resolved_thresholds(
    th: dict[str, Any],
    *,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    camera_mode: str = DEFAULT_CAMERA_MODE,
) -> None:
    if th["max_white_clip"] is not None and not (0.0 <= th["max_white_clip"] <= 1.0):
        raise ValueError(f"max_white_clip must be in [0, 1], got {th['max_white_clip']}")
    if th["max_black_clip"] is not None and not (0.0 <= th["max_black_clip"] <= 1.0):
        raise ValueError(f"max_black_clip must be in [0, 1], got {th['max_black_clip']}")
    if th["max_luma_mean"] is not None and not (0.0 <= th["max_luma_mean"] <= 255.0):
        raise ValueError(f"max_luma_mean must be in [0, 255], got {th['max_luma_mean']}")
    if th["min_luma_mean"] is not None and not (0.0 <= th["min_luma_mean"] <= 255.0):
        raise ValueError(f"min_luma_mean must be in [0, 255], got {th['min_luma_mean']}")
    if (
        th["max_luma_mean"] is not None
        and th["min_luma_mean"] is not None
        and th["min_luma_mean"] >= th["max_luma_mean"]
    ):
        raise ValueError(f"min_luma_mean ({th['min_luma_mean']}) must be < max_luma_mean ({th['max_luma_mean']})")
    if th["dimmed_min_p99"] is not None and not (0.0 <= th["dimmed_min_p99"] <= 255.0):
        raise ValueError(f"dimmed_min_p99 must be in [0, 255], got {th['dimmed_min_p99']}")
    if th["dimmed_min_ceil_clip"] is not None and not (0.0 <= th["dimmed_min_ceil_clip"] <= 1.0):
        raise ValueError(f"dimmed_min_ceil_clip must be in [0, 1], got {th['dimmed_min_ceil_clip']}")
    if th["dimmed_max_luma_std"] is not None and th["dimmed_max_luma_std"] < 0.0:
        raise ValueError(f"dimmed_max_luma_std must be >= 0, got {th['dimmed_max_luma_std']}")
    if th["dimmed_max_sobel"] is not None and th["dimmed_max_sobel"] < 0.0:
        raise ValueError(f"dimmed_max_sobel must be >= 0, got {th['dimmed_max_sobel']}")
    if th["min_dynamic_range"] is not None and not (0.0 <= th["min_dynamic_range"] <= 255.0):
        raise ValueError(f"min_dynamic_range must be in [0, 255], got {th['min_dynamic_range']}")
    if th["min_luma_std"] is not None and th["min_luma_std"] < 0.0:
        raise ValueError(f"min_luma_std must be >= 0, got {th['min_luma_std']}")
    if th["min_sharpness"] is not None and th["min_sharpness"] < 0.0:
        raise ValueError(f"min_sharpness must be >= 0, got {th['min_sharpness']}")
    if th["min_sharpness_norm"] is not None and th["min_sharpness_norm"] < 0.0:
        raise ValueError(f"min_sharpness_norm must be >= 0, got {th['min_sharpness_norm']}")
    if not (0.0 < min_bad_frame_ratio <= 1.0):
        raise ValueError(f"min_bad_frame_ratio must be in (0, 1], got {min_bad_frame_ratio}")
    if camera_mode not in ("any", "all"):
        raise ValueError(f"camera_mode must be 'any' or 'all', got {camera_mode!r}")


_DEFAULT_FRAME_THRESHOLDS: dict[str, Any] = resolve_thresholds(preset=DEFAULT_PRESET)


def _uint8_percentiles(arr: np.ndarray, pcts: tuple[float, ...]) -> tuple[float, ...]:
    """Exact linear-interpolated percentiles for uint8 via 256-bin histogram (~50x faster than np.percentile)."""
    flat = arr.ravel()
    n = flat.size
    if n == 0:
        return tuple(0.0 for _ in pcts)
    cdf = np.cumsum(np.bincount(flat, minlength=256))
    last = n - 1
    out: list[float] = []
    for q in pcts:
        idx = (float(q) / 100.0) * last
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        v_lo = int(np.searchsorted(cdf, lo + 1))
        if hi == lo:
            out.append(float(v_lo))
        else:
            v_hi = int(np.searchsorted(cdf, hi + 1))
            out.append(float(v_lo + (idx - lo) * (v_hi - v_lo)))
    return tuple(out)


def to_luma(image: np.ndarray) -> np.ndarray:
    """Convert an HxWx3 RGB, HxWx4 RGBA, HxWx1, or HxW grayscale frame (scale 0..255) to float32 luma."""
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError(f"image must be non-empty, got shape {arr.shape}")
    if arr.ndim == 2:
        luma = arr.astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        luma = arr[:, :, 0].astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[:, :, :3].astype(np.float32, copy=False)
        luma = rgb @ LUMA_WEIGHTS
    else:
        raise ValueError(f"Expected 2D or 3D (1/3/4 ch) image, got shape {arr.shape}")
    if not np.isfinite(luma).all():
        raise ValueError("image must contain finite values")
    return luma


def _laplacian_var(gray: np.ndarray) -> float:
    """4-neighbor discrete Laplacian variance of a 2D float32 array."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(lap.var())


def _sobel_mean(gray: np.ndarray) -> float:
    """Mean 3x3 unnormalized Sobel gradient magnitude of a 2D float32 array."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    gx = -gray[:-2, :-2] + gray[:-2, 2:] - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:] - gray[2:, :-2] + gray[2:, 2:]
    gy = -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:] + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    return float(np.hypot(gx, gy).mean())


def _diag_noise_sigma(gray: np.ndarray) -> float:
    """Estimate i.i.d. per-pixel noise std via MAD of the 2x2 diagonal wavelet difference."""
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return 0.0
    diag = (gray[:-1, :-1] - gray[:-1, 1:] - gray[1:, :-1] + gray[1:, 1:]) * 0.5
    return float(np.median(np.abs(diag)) / _MAD_GAUSS_SCALE)


def frame_imaging_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute exposure, compound whiteout, dimmed-whiteout, dynamic-range, noise, and sharpness metrics."""
    arr = np.asarray(image)
    luma = to_luma(arr)
    h, w = luma.shape
    luma_mean = float(luma.mean())
    luma_std = float(luma.std())
    p5, p50, p95, p99 = (float(x) for x in np.percentile(luma, (5.0, 50.0, 95.0, 99.0)))
    dynamic_range = float(p95 - p5)

    r0 = int(h * ROI_Y_START)
    r1 = max(r0 + 1, int(h * ROI_Y_END))
    c0 = int(w * ROI_X_START)
    c1 = max(c0 + 1, int(w * ROI_X_END))

    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[:, :, :3]
        r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        white_mask = (r_ch >= WHITE_LEVEL) & (g_ch >= WHITE_LEVEL) & (b_ch >= WHITE_LEVEL)
        if rgb.dtype == np.uint8:
            p99_r = _uint8_percentiles(r_ch, (99.0,))[0]
            p99_g = _uint8_percentiles(g_ch, (99.0,))[0]
            p99_b = _uint8_percentiles(b_ch, (99.0,))[0]
        else:
            p99_r = float(np.percentile(r_ch, 99.0))
            p99_g = float(np.percentile(g_ch, 99.0))
            p99_b = float(np.percentile(b_ch, 99.0))
        ceil_clip_6 = float(
            (
                (r_ch >= p99_r - CEIL_CLIP_MARGIN)
                & (g_ch >= p99_g - CEIL_CLIP_MARGIN)
                & (b_ch >= p99_b - CEIL_CLIP_MARGIN)
            ).mean()
        )
    else:
        white_mask = luma >= WHITE_LEVEL
        ceil_clip_6 = float((luma >= p99 - CEIL_CLIP_MARGIN).mean())

    white_clip_frac = float(white_mask.mean())
    roi_white_clip_frac = float(white_mask[r0:r1, c0:c1].mean())
    black_clip_frac = float((luma <= BLACK_LUMA).mean())

    sobel_mean = _sobel_mean(luma)
    raw_lap_var = _laplacian_var(luma)
    noise_sigma = _diag_noise_sigma(luma)

    if h >= 8 and w >= 8:
        g2 = luma[: (h // 2) * 2, : (w // 2) * 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        lap2_var = _laplacian_var(g2)
        sig2 = _diag_noise_sigma(g2)
        # 4-neighbor Laplacian variance of white noise with std sig2 is (1+1+1+1+16) * sig2^2 = 20 * sig2^2.
        sharpness = max(0.0, lap2_var - 20.0 * (sig2 * sig2))
        noise_var_est = (2.0 * sig2) ** 2
    else:
        sharpness = max(0.0, raw_lap_var - 20.0 * (noise_sigma * noise_sigma))
        noise_var_est = noise_sigma * noise_sigma

    signal_var = max(luma_std * luma_std - noise_var_est, 1.0)
    sharpness_norm = float(sharpness / signal_var)

    return {
        "luma_mean": luma_mean,
        "luma_std": luma_std,
        "luma_p5": p5,
        "luma_p50": p50,
        "luma_p95": p95,
        "luma_p99": p99,
        "dynamic_range": dynamic_range,
        "white_clip_frac": white_clip_frac,
        "roi_white_clip_frac": roi_white_clip_frac,
        "ceil_clip_6": ceil_clip_6,
        "sobel_mean": sobel_mean,
        "black_clip_frac": black_clip_frac,
        "laplacian_var": raw_lap_var,
        "noise_sigma": noise_sigma,
        "sharpness": float(sharpness),
        "sharpness_norm": sharpness_norm,
    }


def _eval_whiteout_clause(metrics: dict[str, float], clause: dict[str, float]) -> tuple[bool, float]:
    """Evaluate one conjunctive whiteout clause -> (matched, signed normalized margin where >= 0 iff matched)."""
    matched = True
    margins: list[float] = []
    if "min_white_clip" in clause:
        t = clause["min_white_clip"]
        v = float(metrics["white_clip_frac"])
        matched = matched and (v >= t)
        margins.append((v - t) / max(t, 1e-6))
    if "min_roi_white_clip" in clause:
        t = clause["min_roi_white_clip"]
        v = float(metrics.get("roi_white_clip_frac", metrics["white_clip_frac"]))
        matched = matched and (v >= t)
        margins.append((v - t) / max(t, 1e-6))
    if "min_luma_mean" in clause:
        t = clause["min_luma_mean"]
        v = float(metrics["luma_mean"])
        matched = matched and (v >= t)
        margins.append((v - t) / max(t, 1e-6))
    if "max_luma_std" in clause:
        t = clause["max_luma_std"]
        v = float(metrics["luma_std"])
        matched = matched and (v <= t)
        margins.append((t - v) / max(t, 1e-6))
    return matched, (min(margins) if margins else -1.0)


def _eval_overexposed(metrics: dict[str, float], th: dict[str, Any]) -> tuple[bool, float | None]:
    """Evaluate compound + standalone overexposure rules -> (matched, signed normalized margin or None if disabled)."""
    matched = False
    parts: list[float] = []
    for clause in th["whiteout_rules"]:
        cm_hit, cm = _eval_whiteout_clause(metrics, clause)
        matched = matched or cm_hit
        parts.append(cm)
    if th["max_white_clip"] is not None:
        t = float(th["max_white_clip"])
        v = float(metrics["white_clip_frac"])
        matched = matched or (v >= t)
        parts.append((v - t) / max(t, 1e-6))
    if th["max_luma_mean"] is not None:
        t = float(th["max_luma_mean"])
        v = float(metrics["luma_mean"])
        matched = matched or (v >= t)
        parts.append((v - t) / max(t, 1e-6))
    return matched, (max(parts) if parts else None)


def _eval_dimmed_whiteout(
    metrics: dict[str, float],
    th: dict[str, Any],
    *,
    over_hit: bool = False,
    over_margin: float | None = None,
) -> tuple[bool, float | None]:
    """Evaluate conjunctive dimmed-whiteout rule -> (matched, signed margin or None if disabled).

    Dimmed whiteouts arise when Isaac Sim clips RGB to 255 before `imaging.perturb()` multiplies by `brightness < 1.0`,
    leaving pixels on a flat sub-250 ceiling plateau (`p99 >= 180`, `ceil_clip_6 >= 0.80`, low `luma_std` and `sobel`).
    Suppressing `dimmed_whiteout` only when `over_hit` is True avoids double-counting ordinary `RGB=255` whiteouts
    without creating a blind spot for slightly dimmed near-250 plateaus (`0.50 <= w250 < 0.80`).
    """
    if th["dimmed_min_ceil_clip"] is None:
        return False, None
    # If required dimmed metrics are absent (e.g. legacy sidecar without ceil_clip_6/sobel_mean), do not false-flag.
    if "ceil_clip_6" not in metrics or "sobel_mean" not in metrics or "luma_p99" not in metrics:
        return False, None
    matched = True
    margins: list[float] = []
    if th["dimmed_min_p99"] is not None:
        t = float(th["dimmed_min_p99"])
        v = float(metrics["luma_p99"])
        matched = matched and (v >= t)
        margins.append((v - t) / max(t, 1e-6))
    t_cc = float(th["dimmed_min_ceil_clip"])
    v_cc = float(metrics["ceil_clip_6"])
    matched = matched and (v_cc >= t_cc)
    margins.append((v_cc - t_cc) / max(t_cc, 1e-6))
    if th["dimmed_max_luma_std"] is not None:
        t = float(th["dimmed_max_luma_std"])
        v = float(metrics["luma_std"])
        matched = matched and (v <= t)
        margins.append((t - v) / max(t, 1e-6))
    if th["dimmed_max_sobel"] is not None:
        t = float(th["dimmed_max_sobel"])
        v = float(metrics["sobel_mean"])
        matched = matched and (v <= t)
        margins.append((t - v) / max(t, 1e-6))
    raw_margin = min(margins) if margins else None
    if over_hit:
        suppressed = -max(float(over_margin) if over_margin is not None else 0.0, 1e-6)
        return False, (min(raw_margin, suppressed) if raw_margin is not None else suppressed)
    return matched, raw_margin


def _frame_defect_flags_resolved(metrics: dict[str, float], th: dict[str, Any]) -> dict[str, bool]:
    over_hit, over_margin = _eval_overexposed(metrics, th)
    dimmed_hit, _ = _eval_dimmed_whiteout(metrics, th, over_hit=over_hit, over_margin=over_margin)

    under_hit = (
        th["max_black_clip"] is not None and float(metrics["black_clip_frac"]) >= float(th["max_black_clip"])
    ) or (th["min_luma_mean"] is not None and float(metrics["luma_mean"]) <= float(th["min_luma_mean"]))
    low_contrast_hit = (
        th["min_dynamic_range"] is not None and float(metrics["dynamic_range"]) < float(th["min_dynamic_range"])
    ) or (th["min_luma_std"] is not None and float(metrics["luma_std"]) < float(th["min_luma_std"]))
    blurry_hit = (th["min_sharpness"] is not None and float(metrics["sharpness"]) < float(th["min_sharpness"])) or (
        th["min_sharpness_norm"] is not None and float(metrics["sharpness_norm"]) < float(th["min_sharpness_norm"])
    )
    return {
        "overexposed": bool(over_hit),
        "dimmed_whiteout": bool(dimmed_hit),
        "underexposed": bool(under_hit),
        "low_contrast": bool(low_contrast_hit),
        "blurry": bool(blurry_hit),
    }


def _defect_margin_resolved(metrics: dict[str, float], kind: str, th: dict[str, Any]) -> float | None:
    """Signed normalized distance past threshold (>= 0 or > 0 violates threshold, <= 0 clean; None if disabled)."""
    parts: list[float] = []
    if kind == "overexposed":
        _, om = _eval_overexposed(metrics, th)
        return om
    if kind == "dimmed_whiteout":
        over_hit, over_margin = _eval_overexposed(metrics, th)
        _, dm = _eval_dimmed_whiteout(metrics, th, over_hit=over_hit, over_margin=over_margin)
        return dm
    if kind == "underexposed":
        if th["max_black_clip"] is not None:
            t = float(th["max_black_clip"])
            parts.append((float(metrics["black_clip_frac"]) - t) / max(t, 1e-6))
        if th["min_luma_mean"] is not None:
            t = float(th["min_luma_mean"])
            parts.append((t - float(metrics["luma_mean"])) / max(t, 1e-6))
        return max(parts) if parts else None
    if kind == "low_contrast":
        if th["min_dynamic_range"] is not None:
            t = float(th["min_dynamic_range"])
            parts.append((t - float(metrics["dynamic_range"])) / max(t, 1e-6))
        if th["min_luma_std"] is not None:
            t = float(th["min_luma_std"])
            parts.append((t - float(metrics["luma_std"])) / max(t, 1e-6))
        return max(parts) if parts else None
    if kind == "blurry":
        if th["min_sharpness"] is not None:
            t = float(th["min_sharpness"])
            parts.append((t - float(metrics["sharpness"])) / max(t, 1e-6))
        if th["min_sharpness_norm"] is not None:
            t = float(th["min_sharpness_norm"])
            parts.append((t - float(metrics["sharpness_norm"])) / max(t, 1e-6))
        return max(parts) if parts else None
    raise ValueError(f"Unknown defect kind: {kind!r}")


def frame_defect_flags(
    metrics: dict[str, float],
    *,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
) -> dict[str, bool]:
    """Evaluate the five imaging defect flags on a single frame's metric dict."""
    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    return _frame_defect_flags_resolved(metrics, th)


def _defect_margin(
    metrics: dict[str, float],
    kind: str,
    *,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
) -> float | None:
    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    return _defect_margin_resolved(metrics, kind, th)


def _required_bad_frames(n: int, min_bad_frame_ratio: float) -> int:
    """Minimum number of failing sampled frames required to flag a camera (exact match with float ratio)."""
    if n <= 0:
        return 0
    return max(1, min(n, math.ceil(min_bad_frame_ratio * n - 1e-12)))


def _frame_sample_summary(fidx: int, margin: float, rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "frame_index": int(fidx),
        "margin": round(float(margin), 5),
        "luma_mean": round(float(rec["luma_mean"]), 2),
        "luma_std": round(float(rec["luma_std"]), 2),
        "luma_p99": round(float(rec.get("luma_p99", 0.0)), 2),
        "dynamic_range": round(float(rec["dynamic_range"]), 2),
        "white_clip_frac": round(float(rec["white_clip_frac"]), 4),
        "roi_white_clip_frac": round(float(rec.get("roi_white_clip_frac", rec["white_clip_frac"])), 4),
        "ceil_clip_6": round(float(rec.get("ceil_clip_6", 0.0)), 4),
        "sobel_mean": round(float(rec.get("sobel_mean", 0.0)), 2),
        "black_clip_frac": round(float(rec["black_clip_frac"]), 4),
        "sharpness": round(float(rec["sharpness"]), 2),
        "sharpness_norm": round(float(rec["sharpness_norm"]), 5),
    }


def _prefiltered_clean_summary() -> dict[str, Any]:
    return {
        "frames_sampled": 0,
        "decode_errors": 0,
        "prefiltered_clean": True,
        "bad_counts": {k: 0 for k in DEFECT_KINDS},
        "bad_ratios": {k: 0.0 for k in DEFECT_KINDS},
        "margins": {k: None for k in DEFECT_KINDS},
        "worst_frames": {},
        "deciding_frames": {},
    }


def aggregate_camera_metrics(
    frame_records: list[dict[str, Any]],
    *,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    decode_errors: int = 0,
) -> dict[str, Any]:
    """Aggregate per-frame imaging metrics for a single camera stream into an episode-level summary."""
    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    _validate_resolved_thresholds(th, min_bad_frame_ratio=min_bad_frame_ratio)
    return _aggregate_camera_metrics_resolved(
        frame_records,
        th=th,
        min_bad_frame_ratio=min_bad_frame_ratio,
        decode_errors=decode_errors,
    )


def _aggregate_camera_metrics_resolved(
    frame_records: list[dict[str, Any]],
    *,
    th: dict[str, Any],
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    decode_errors: int = 0,
) -> dict[str, Any]:
    n = len(frame_records)
    if n == 0:
        return {
            "frames_sampled": 0,
            "decode_errors": int(decode_errors),
            "bad_counts": {k: 0 for k in DEFECT_KINDS},
            "bad_ratios": {k: 0.0 for k in DEFECT_KINDS},
            "margins": {k: None for k in DEFECT_KINDS},
            "worst_frames": {},
            "deciding_frames": {},
        }

    def _vals(key: str, default: float = 0.0) -> np.ndarray:
        return np.array([float(r.get(key, default)) for r in frame_records], dtype=np.float64)

    luma_mean = _vals("luma_mean")
    luma_std = _vals("luma_std")
    luma_p99 = _vals("luma_p99")
    dynamic_range = _vals("dynamic_range")
    white_clip = _vals("white_clip_frac")
    roi_white_clip = np.array(
        [float(r.get("roi_white_clip_frac", r["white_clip_frac"])) for r in frame_records], dtype=np.float64
    )
    ceil_clip_6 = _vals("ceil_clip_6")
    sobel_mean = _vals("sobel_mean")
    black_clip = _vals("black_clip_frac")
    sharpness = _vals("sharpness")
    sharpness_norm = _vals("sharpness_norm")
    lap_var = _vals("laplacian_var")
    noise_sigma = _vals("noise_sigma")

    bad_counts = {k: 0 for k in DEFECT_KINDS}
    margins: dict[str, float | None] = {}
    worst_frames: dict[str, dict[str, Any]] = {}
    deciding_frames: dict[str, dict[str, Any]] = {}

    frame_margins: dict[str, list[tuple[float, int, dict[str, Any]]]] = {k: [] for k in DEFECT_KINDS}
    for pos, rec in enumerate(frame_records):
        flags = _frame_defect_flags_resolved(rec, th)
        fidx = int(rec.get("frame_index", pos))
        for kind in DEFECT_KINDS:
            if flags[kind]:
                bad_counts[kind] += 1
            m = _defect_margin_resolved(rec, kind, th)
            if m is not None:
                frame_margins[kind].append((m, fidx, rec))

    k_req = _required_bad_frames(n, min_bad_frame_ratio)
    for kind in DEFECT_KINDS:
        items = frame_margins[kind]
        if not items:
            margins[kind] = None
            continue
        desc = sorted(items, key=lambda x: x[0], reverse=True)
        dec_m, dec_fidx, dec_rec = desc[k_req - 1]
        best_m, best_fidx, best_rec = desc[0]
        margins[kind] = float(dec_m)
        deciding_frames[kind] = _frame_sample_summary(dec_fidx, dec_m, dec_rec)
        worst_frames[kind] = _frame_sample_summary(best_fidx, best_m, best_rec)

    return {
        "frames_sampled": n,
        "decode_errors": int(decode_errors),
        "luma_mean_median": round(float(np.median(luma_mean)), 3),
        "luma_mean_min": round(float(luma_mean.min()), 3),
        "luma_mean_max": round(float(luma_mean.max()), 3),
        "luma_std_median": round(float(np.median(luma_std)), 3),
        "luma_std_min": round(float(luma_std.min()), 3),
        "luma_p99_median": round(float(np.median(luma_p99)), 3),
        "dynamic_range_median": round(float(np.median(dynamic_range)), 3),
        "dynamic_range_min": round(float(dynamic_range.min()), 3),
        "white_clip_median": round(float(np.median(white_clip)), 5),
        "white_clip_max": round(float(white_clip.max()), 5),
        "roi_white_clip_median": round(float(np.median(roi_white_clip)), 5),
        "roi_white_clip_max": round(float(roi_white_clip.max()), 5),
        "ceil_clip_6_median": round(float(np.median(ceil_clip_6)), 5),
        "ceil_clip_6_max": round(float(ceil_clip_6.max()), 5),
        "sobel_mean_median": round(float(np.median(sobel_mean)), 3),
        "sobel_mean_min": round(float(sobel_mean.min()), 3),
        "black_clip_median": round(float(np.median(black_clip)), 5),
        "black_clip_max": round(float(black_clip.max()), 5),
        "sharpness_median": round(float(np.median(sharpness)), 3),
        "sharpness_min": round(float(sharpness.min()), 3),
        "sharpness_norm_median": round(float(np.median(sharpness_norm)), 5),
        "sharpness_norm_min": round(float(sharpness_norm.min()), 5),
        "laplacian_var_median": round(float(np.median(lap_var)), 3),
        "noise_sigma_median": round(float(np.median(noise_sigma)), 3),
        "bad_counts": bad_counts,
        "bad_ratios": {k: round(bad_counts[k] / n, 4) for k in DEFECT_KINDS},
        "bad_thresholds": th,
        "margins": {k: (round(v, 5) if v is not None else None) for k, v in margins.items()},
        "worst_frames": worst_frames,
        "deciding_frames": deciding_frames,
    }


def _kind_enabled(kind: str, th: dict[str, Any]) -> bool:
    if kind == "overexposed":
        return bool(th["whiteout_rules"]) or th["max_white_clip"] is not None or th["max_luma_mean"] is not None
    if kind == "dimmed_whiteout":
        return th["dimmed_min_ceil_clip"] is not None
    if kind == "underexposed":
        return th["max_black_clip"] is not None or th["min_luma_mean"] is not None
    if kind == "low_contrast":
        return th["min_dynamic_range"] is not None or th["min_luma_std"] is not None
    if kind == "blurry":
        return th["min_sharpness"] is not None or th["min_sharpness_norm"] is not None
    return True


def _is_wrist_camera(cam_name: str) -> bool:
    return "wrist" in cam_name.lower()


def _camera_reasons_resolved(
    cam: str,
    m: dict[str, Any],
    *,
    th: dict[str, Any],
    min_bad_frame_ratio: float,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
) -> list[str]:
    reasons: list[str] = []
    decode_errs = int(m.get("decode_errors", 0))
    if decode_errs > 0:
        reasons.append(f"{cam}: decode_error ({decode_errs} unreadable frame(s))")
    n = int(m.get("frames_sampled", 0))
    if n <= 0:
        return reasons

    is_wrist_guarded = wrist_safe and _is_wrist_camera(cam)
    skip_kinds = _WRIST_SAFE_SKIP_KINDS if is_wrist_guarded else frozenset()
    bad_counts = m.get("bad_counts")
    recorded_th = m.get("bad_thresholds")
    use_bad_counts = isinstance(bad_counts, dict) and (
        recorded_th == th
        or (recorded_th is None and th == _DEFAULT_FRAME_THRESHOLDS and "dimmed_whiteout" in bad_counts)
    )
    if use_bad_counts:
        k_req = _required_bad_frames(n, min_bad_frame_ratio)
        wrist_dark_or_flat = is_wrist_guarded and (
            int(bad_counts.get("underexposed", 0)) >= k_req or int(bad_counts.get("low_contrast", 0)) >= k_req
        )
        for kind in DEFECT_KINDS:
            if kind in skip_kinds or not _kind_enabled(kind, th):
                continue
            if kind == "blurry" and wrist_dark_or_flat:
                continue
            cnt = int(bad_counts.get(kind, 0))
            if cnt > 0 and cnt >= k_req:
                if kind == "overexposed":
                    reasons.append(
                        f"{cam}: overexposed (white_clip={float(m.get('white_clip_median', 0.0)):.3f}, "
                        f"roi_w250={float(m.get('roi_white_clip_median', m.get('white_clip_median', 0.0))):.3f}, "
                        f"luma_mean={float(m.get('luma_mean_median', 0.0)):.1f}, "
                        f"luma_std={float(m.get('luma_std_median', 0.0)):.1f}, bad={cnt}/{n})"
                    )
                elif kind == "dimmed_whiteout":
                    reasons.append(
                        f"{cam}: dimmed_whiteout (p99={float(m.get('luma_p99_median', 0.0)):.1f}, "
                        f"ceil_clip_6={float(m.get('ceil_clip_6_median', 0.0)):.3f}, "
                        f"luma_std={float(m.get('luma_std_median', 0.0)):.1f}, "
                        f"sobel={float(m.get('sobel_mean_median', 0.0)):.2f}, bad={cnt}/{n})"
                    )
                elif kind == "underexposed":
                    reasons.append(
                        f"{cam}: underexposed (black_clip={float(m.get('black_clip_median', 0.0)):.3f}, "
                        f"luma_mean={float(m.get('luma_mean_median', 0.0)):.1f}, bad={cnt}/{n})"
                    )
                elif kind == "low_contrast":
                    reasons.append(
                        f"{cam}: low_contrast (dynamic_range={float(m.get('dynamic_range_median', 0.0)):.1f}, "
                        f"luma_std={float(m.get('luma_std_median', 0.0)):.1f}, bad={cnt}/{n})"
                    )
                elif kind == "blurry":
                    reasons.append(
                        f"{cam}: blurry (sharpness={float(m.get('sharpness_median', 0.0)):.1f}, "
                        f"sharpness_norm={float(m.get('sharpness_norm_median', 0.0)):.4f}, bad={cnt}/{n})"
                    )
        return reasons

    # Fallback for compact sidecar summaries without matching per-frame bad_counts: evaluate median metrics directly.
    summary_frame: dict[str, float] = {
        "luma_mean": float(m.get("luma_mean_median", 128.0)),
        "luma_std": float(m.get("luma_std_median", 50.0)),
        "dynamic_range": float(m.get("dynamic_range_median", 150.0)),
        "white_clip_frac": float(m.get("white_clip_median", 0.0)),
        "roi_white_clip_frac": float(m.get("roi_white_clip_median", m.get("white_clip_median", 0.0))),
        "black_clip_frac": float(m.get("black_clip_median", 0.0)),
        "sharpness": float(m.get("sharpness_median", 100.0)),
        "sharpness_norm": float(m.get("sharpness_norm_median", 0.05)),
    }
    if "ceil_clip_6_median" in m and "sobel_mean_median" in m and "luma_p99_median" in m:
        summary_frame["luma_p99"] = float(m["luma_p99_median"])
        summary_frame["ceil_clip_6"] = float(m["ceil_clip_6_median"])
        summary_frame["sobel_mean"] = float(m["sobel_mean_median"])

    flags = _frame_defect_flags_resolved(summary_frame, th)
    if flags["overexposed"] and "overexposed" not in skip_kinds:
        reasons.append(
            f"{cam}: overexposed (white_clip={summary_frame['white_clip_frac']:.3f}, "
            f"roi_w250={summary_frame['roi_white_clip_frac']:.3f}, "
            f"luma_mean={summary_frame['luma_mean']:.1f}, luma_std={summary_frame['luma_std']:.1f})"
        )
    if flags["dimmed_whiteout"] and "dimmed_whiteout" not in skip_kinds:
        reasons.append(
            f"{cam}: dimmed_whiteout (p99={summary_frame['luma_p99']:.1f}, "
            f"ceil_clip_6={summary_frame['ceil_clip_6']:.3f}, "
            f"luma_std={summary_frame['luma_std']:.1f}, sobel={summary_frame['sobel_mean']:.2f})"
        )
    if flags["underexposed"] and "underexposed" not in skip_kinds:
        reasons.append(
            f"{cam}: underexposed (black_clip={summary_frame['black_clip_frac']:.3f}, "
            f"luma_mean={summary_frame['luma_mean']:.1f})"
        )
    if flags["low_contrast"] and "low_contrast" not in skip_kinds:
        reasons.append(
            f"{cam}: low_contrast (dynamic_range={summary_frame['dynamic_range']:.1f}, "
            f"luma_std={summary_frame['luma_std']:.1f})"
        )
    if (
        flags["blurry"]
        and "blurry" not in skip_kinds
        and not (is_wrist_guarded and (flags["underexposed"] or flags["low_contrast"]))
    ):
        reasons.append(
            f"{cam}: blurry (sharpness={summary_frame['sharpness']:.1f}, "
            f"sharpness_norm={summary_frame['sharpness_norm']:.4f})"
        )
    return reasons


def imaging_reasons(
    cameras_or_imaging: dict[str, Any],
    *,
    cameras: Any = _UNSET,
    camera_mode: str = DEFAULT_CAMERA_MODE,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
) -> list[str]:
    """Return human-readable imaging defect reasons for a `{cameras: {...}}` or `{cam: metrics}` mapping.

    When `cameras` is omitted (`_UNSET`), all cameras present in the mapping are evaluated (preserving direct caller
    semantics). Pass `cameras=None` (wrist-safe default: `cam_high`/`cam_head`), `cameras="all"`, or explicit camera
    names to apply the same camera selection as `check_hdf5_episode` / `scan_lerobot`.
    """
    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    _validate_resolved_thresholds(th, min_bad_frame_ratio=min_bad_frame_ratio, camera_mode=camera_mode)
    return _imaging_reasons_resolved(
        cameras_or_imaging,
        cameras=cameras,
        camera_mode=camera_mode,
        th=th,
        min_bad_frame_ratio=min_bad_frame_ratio,
        wrist_safe=wrist_safe,
    )


def _imaging_reasons_resolved(
    cameras_or_imaging: dict[str, Any],
    *,
    cameras: Any = _UNSET,
    camera_mode: str,
    th: dict[str, Any],
    min_bad_frame_ratio: float,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
) -> list[str]:
    cams = cameras_or_imaging.get("cameras", cameras_or_imaging) if isinstance(cameras_or_imaging, dict) else {}
    if not isinstance(cams, dict) or not cams:
        return []

    cam_names = sorted(c for c, m in cams.items() if isinstance(m, dict))
    if not cam_names:
        return []
    if cameras is not _UNSET:
        cam_names = _select_cameras(cam_names, cameras, source_desc="sidecar imaging")

    per_cam: dict[str, list[str]] = {}
    for cam in cam_names:
        m = cams[cam]
        per_cam[cam] = _camera_reasons_resolved(
            cam,
            m,
            th=th,
            min_bad_frame_ratio=min_bad_frame_ratio,
            wrist_safe=wrist_safe,
        )
    if not per_cam:
        return []
    if camera_mode == "all":
        decode_reasons = [r for rs in per_cam.values() for r in rs if reason_kind(r) == "decode_error"]
        if decode_reasons:
            return decode_reasons
        if not all(per_cam.values()):
            return []
    return [r for cam in sorted(per_cam) for r in per_cam[cam]]


def has_imaging_metrics(imaging_dict: dict | None) -> bool:
    """True if a sidecar's `imaging` dict already contains per-camera imaging quality summaries."""
    if not isinstance(imaging_dict, dict):
        return False
    cams = imaging_dict.get("cameras")
    if not isinstance(cams, dict) or not cams:
        return False
    required = (
        "luma_mean_median",
        "white_clip_median",
        "black_clip_median",
        "dynamic_range_median",
        "sharpness_median",
    )
    return all(isinstance(m, dict) and all(k in m for k in required) for m in cams.values())


def sidecar_supports_query(
    imaging_dict: dict | None,
    *,
    cameras: str | list[str] | tuple[str, ...] | set[str] | None = None,
    available_cameras: list[str] | tuple[str, ...] | None = None,
    frames_per_episode: int | None = DEFAULT_FRAMES_PER_EPISODE,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    has_hdf5: bool = False,
) -> bool:
    """True when a cached sidecar `imaging` summary satisfies the requested query without re-reading HDF5."""
    if frames_per_episode != DEFAULT_FRAMES_PER_EPISODE:
        return False
    if not has_imaging_metrics(imaging_dict):
        return False
    assert imaging_dict is not None
    cams = imaging_dict["cameras"]
    sidecar_cams = sorted(cams)
    pool_cams = sorted(available_cameras) if available_cameras else sidecar_cams
    try:
        needed_cams = _select_cameras(pool_cams, cameras, source_desc="sidecar imaging")
    except ValueError:
        return False
    if not needed_cams or not all(c in cams for c in needed_cams):
        return False
    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    exact_counts = all(
        isinstance(cams[c].get("bad_counts"), dict)
        and (
            cams[c].get("bad_thresholds") == th
            or (
                cams[c].get("bad_thresholds") is None
                and th == _DEFAULT_FRAME_THRESHOLDS
                and "dimmed_whiteout" in cams[c]["bad_counts"]
            )
        )
        for c in needed_cams
    )
    if exact_counts:
        return True
    # When the raw HDF5 is readable on disk, do not trust legacy/compact median-only sidecars (which lack per-frame
    # counts and may predate RGB w250 / roi_w250 / dimmed_whiteout metrics).
    if has_hdf5:
        return False
    return True


def reason_kind(text: str) -> str:
    for token, kind in REASON_KINDS:
        if token in text:
            return kind
    return "other"


def sample_frame_indices(num_frames: int, frames_per_episode: int | None) -> list[int]:
    """Select up to `frames_per_episode` uniformly spaced frame indices in `[0, num_frames - 1]`."""
    if frames_per_episode is not None and frames_per_episode < 0:
        raise ValueError(f"frames_per_episode must be >= 0 or None, got {frames_per_episode}")
    if num_frames <= 0:
        return []
    if frames_per_episode is None or frames_per_episode == 0 or frames_per_episode >= num_frames:
        return list(range(num_frames))
    if frames_per_episode == 1:
        return [num_frames // 2]
    return sorted({int(round(i * (num_frames - 1) / (frames_per_episode - 1))) for i in range(frames_per_episode)})


def _is_depth_key(name: str) -> bool:
    return "depth" in name.lower()


def _parse_camera_filter(cameras: str | list[str] | tuple[str, ...] | set[str] | None) -> set[str] | None:
    if cameras is None:
        return None
    if isinstance(cameras, str):
        items = [c.strip() for c in cameras.split(",") if c.strip()]
    else:
        items = [str(c).strip() for c in cameras if str(c).strip()]
    return set(items) if items else None


def _camera_aliases(name: str) -> set[str]:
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


def _camera_matches_filter(cam_name: str, cam_filter: set[str] | None) -> bool:
    if not cam_filter:
        return True
    if any(t.lower() in ("all", "*") for t in cam_filter):
        return True
    cam_aliases = _camera_aliases(cam_name)
    for token in cam_filter:
        if cam_aliases & _camera_aliases(token):
            return True
    return False


def _select_cameras(
    available: list[str],
    cameras: str | list[str] | tuple[str, ...] | set[str] | None,
    *,
    source_desc: str,
) -> list[str]:
    """Select cameras to inspect.

    - `cameras=None` (wrist-safe default): prefer `cam_high`/`cam_head` if present; else all non-wrist RGB cameras;
      else all available RGB cameras.
    - `cameras="all"` (or `"*"`): inspect all available RGB cameras.
    - Explicit camera names/aliases: strict match, raising ValueError if nothing matches.
    """
    if not available:
        return []
    cam_filter = _parse_camera_filter(cameras)
    if cam_filter is None:
        head = [c for c in available if _camera_aliases(c) & {"cam_high", "cam_head"}]
        if head:
            return head
        non_wrist = [c for c in available if not _is_wrist_camera(c)]
        return non_wrist or list(available)
    if any(t.lower() in ("all", "*") for t in cam_filter):
        return list(available)
    matched = [c for c in available if _camera_matches_filter(c, cam_filter)]
    if not matched:
        raise ValueError(
            f"No RGB cameras in {source_desc} matched cameras={sorted(cam_filter)}; available: {available}"
        )
    return matched


def decode_jpeg_rgb(buf: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Decode an HDF5 NUL-padded JPEG buffer into an HxWx3 uint8 RGB numpy array."""
    raw = bytes(buf).rstrip(b"\x00")
    if len(raw) < 4 or not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
        raise ValueError("Truncated or corrupt JPEG buffer")
    if importlib.util.find_spec("cv2") is not None:
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("cv2.imdecode failed on JPEG buffer")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _save_rgb_png(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if importlib.util.find_spec("cv2") is not None:
        import cv2

        ok = cv2.imwrite(str(path), cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError(f"cv2.imwrite failed for {path}")
        return
    from PIL import Image

    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path, format="PNG")


def check_hdf5_episode(
    path: Path,
    quality: dict[str, Any] | None = None,
    *,
    cameras: str | list[str] | tuple[str, ...] | set[str] | None = None,
    frames_per_episode: int | None = DEFAULT_FRAMES_PER_EPISODE,
    camera_mode: str = DEFAULT_CAMERA_MODE,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Compute per-camera imaging quality metrics and defect reasons from a raw trajectory HDF5 file."""
    import h5py

    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    _validate_resolved_thresholds(th, min_bad_frame_ratio=min_bad_frame_ratio, camera_mode=camera_mode)
    if frames_per_episode is not None and frames_per_episode < 0:
        raise ValueError(f"frames_per_episode must be >= 0 or None, got {frames_per_episode}")
    cam_metrics: dict[str, dict[str, Any]] = {}

    with h5py.File(path, "r") as f:
        vision = f.get("vision")
        if not isinstance(vision, h5py.Group):
            return {}, ["hdf5: decode_error (missing vision group)"]
        available = [
            c
            for c in sorted(vision.keys())
            if not _is_depth_key(c) and isinstance(vision[c], h5py.Group) and "colors" in vision[c]
        ]
        if not available:
            return {}, ["hdf5: decode_error (no RGB camera color streams under vision/)"]
        if quality and isinstance(quality.get("cameras"), list) and quality["cameras"]:
            declared = [c for c in quality["cameras"] if c in available]
            pool_cams = declared or available
        else:
            pool_cams = available
        cam_names = _select_cameras(pool_cams, cameras, source_desc=str(path))

        expected_frames = int(quality["frames"]) if (quality and quality.get("frames")) else None
        for cam in cam_names:
            stream = vision[cam]["colors"]
            n_frames = min(len(stream), expected_frames) if expected_frames else len(stream)
            picks = sample_frame_indices(n_frames, frames_per_episode)
            records: list[dict[str, Any]] = []
            decode_errors = 0
            if n_frames <= 0:
                decode_errors = max(1, expected_frames or 1)
            for idx in picks:
                try:
                    rgb = decode_jpeg_rgb(stream[idx])
                    rec = frame_imaging_metrics(rgb)
                    rec["frame_index"] = int(idx)
                    records.append(rec)
                except Exception:
                    decode_errors += 1
            cam_metrics[cam] = _aggregate_camera_metrics_resolved(
                records,
                th=th,
                min_bad_frame_ratio=min_bad_frame_ratio,
                decode_errors=decode_errors,
            )

    reasons = _imaging_reasons_resolved(
        cam_metrics,
        camera_mode=camera_mode,
        th=th,
        min_bad_frame_ratio=min_bad_frame_ratio,
        wrist_safe=wrist_safe,
    )
    return cam_metrics, reasons


def _scan_hdf5_worker(task: tuple[int, Path, dict[str, Any] | None, dict[str, Any]]) -> dict[str, Any]:
    ep_idx, hdf5_path, quality, opts = task
    try:
        cams, reasons = check_hdf5_episode(hdf5_path, quality, **opts)
    except ValueError:
        raise
    except Exception as exc:
        cams = {}
        reasons = [f"hdf5: decode_error ({type(exc).__name__}: {exc})"]
    return {
        "episode_index": ep_idx,
        "raw": str(hdf5_path),
        "frames": int((quality or {}).get("frames") or 0),
        "layout_seed": (quality or {}).get("layout_seed"),
        "layout_id": (quality or {}).get("layout_id"),
        "env_cfg": (quality or {}).get("env_cfg"),
        "cameras": cams,
        "reasons": reasons,
    }


def _find_ffmpeg() -> str:
    return shutil.which("ffmpeg", path="/usr/bin") or shutil.which("ffmpeg") or "ffmpeg"


def _find_ffprobe() -> str:
    return shutil.which("ffprobe", path="/usr/bin") or shutil.which("ffprobe") or "ffprobe"


def _probe_video_wh(video_path: Path) -> tuple[int, int]:
    cmd = [
        _find_ffprobe(),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=s=x:p=0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    text = res.stdout.strip().splitlines()[0]
    w_str, h_str = text.split("x")
    return int(w_str), int(h_str)


def _normalize_spans(spans: list[tuple[int, float, float, int]], fps: float) -> list[tuple[int, float, float, int]]:
    """Sort spans by start time and handle both exclusive and inclusive LeRobot v3 to_timestamp conventions."""
    ordered = sorted(spans, key=lambda s: (s[1], s[0]))
    norm: list[tuple[int, float, float, int]] = []
    for i, (ep, start, end, length) in enumerate(ordered):
        eff_len = int(length) if length and length > 0 else max(1, round(max(end - start, 0.0) * fps))
        eff_end = float(end)
        if fps > 0 and eff_len > 0 and (eff_end - start) < (eff_len - 0.5) / fps:
            eff_end = start + eff_len / fps
            if i + 1 < len(ordered):
                eff_end = min(eff_end, float(ordered[i + 1][1]))
        norm.append((int(ep), float(start), eff_end, eff_len))
    return norm


def _stats_rgb_to_luma(val: Any) -> float | None:
    """Convert a LeRobot parquet image stats entry (e.g. `[[[r]], [[g]], [[b]]]`) to BT.601 luma in [0, 1]."""
    if val is None:
        return None
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    if arr.size >= 3:
        return float(arr[0] * 0.299 + arr[1] * 0.587 + arr[2] * 0.114)
    return float(arr[0])


def parquet_episode_is_candidate(
    mean_luma: float | None,
    q10_luma: float | None,
    q50_luma: float | None,
    q90_luma: float | None,
    q99_luma: float | None,
    *,
    check_underexposed: bool = True,
) -> bool:
    """True if episode parquet image stats indicate a potential whiteout, dimmed whiteout, or blackout candidate.

    Returns True conservatively if any stat is missing/None so episodes without stats are never silently skipped.
    """
    if None in (mean_luma, q10_luma, q50_luma, q90_luma, q99_luma):
        return True
    assert mean_luma is not None and q10_luma is not None and q50_luma is not None
    assert q90_luma is not None and q99_luma is not None
    if q90_luma >= PARQUET_PREFILTER_Q90_MIN:
        return True
    if (
        q90_luma < PARQUET_PREFILTER_Q90_MIN
        and mean_luma >= PARQUET_PREFILTER_DIMMED_MEAN_MIN
        and (q99_luma - q10_luma) <= PARQUET_PREFILTER_DIMMED_SPAN_MAX
    ):
        return True
    if check_underexposed and q50_luma <= PARQUET_PREFILTER_Q50_MAX:
        return True
    return False


def _iter_video_sampled_av_sequential(
    video_path: Path,
    spans: list[tuple[int, float, float, int]],
    targets: dict[int, set[int]],
    fps: float,
) -> dict[int, list[dict[str, Any]]]:
    import av

    out: dict[int, list[dict[str, Any]]] = {ep: [] for ep, *_ in spans}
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
                rec = frame_imaging_metrics(rgb)
                rec["frame_index"] = rel_idx
                out[ep].append(rec)
    return out


def _iter_video_sampled_av(
    video_path: Path,
    spans: list[tuple[int, float, float, int]],
    targets: dict[int, set[int]],
    fps: float,
) -> dict[int, list[dict[str, Any]]]:
    """Decode sampled frames with PyAV, using keyframe seeking for sparse targets (~12x faster on g=2 AV1)."""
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

    # Dense sampling (e.g. frames_per_episode=0 / all frames): sequential decode is faster than seeking.
    if total_span_frames > 0 and len(target_list) >= total_span_frames * 0.35:
        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps)

    out: dict[int, list[dict[str, Any]]] = {ep: [] for ep, *_ in spans}
    half_frame = 0.5 / fps
    seek_gap_s = 0.5
    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if stream.time_base is None:
                return _iter_video_sampled_av_sequential(video_path, spans, targets, fps)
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
                        # EOF after seek (e.g. truncated video): verify sequentially to be 100% certain.
                        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps)
                    if cur_t > target_t + half_frame:
                        # Seek overshot target timestamp (broken index / non-zero start): fall back sequentially.
                        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps)
                    if last_seek_first_t is not None and cur_t <= last_seek_first_t + 1e-6:
                        # Landed back on the same keyframe (long GOP or no-op seek): switch to sequential stepping.
                        seek_enabled = False
                    last_seek_first_t = cur_t
                elif frame_iter is None:
                    frame_iter = container.decode(stream)
                    _next_frame()

                while cur_frame is not None and cur_t < target_t - half_frame:
                    _next_frame()

                if cur_frame is None:
                    # Truncated stream before target_t; remaining targets in this file are also unreachable.
                    continue
                if cur_t <= target_t + half_frame:
                    rgb = cur_frame.to_ndarray(format="rgb24")
                    rec = frame_imaging_metrics(rgb)
                    rec["frame_index"] = rel_idx
                    out[ep].append(rec)
                else:
                    # Unexpected timestamp gap; confirm via sequential decode.
                    return _iter_video_sampled_av_sequential(video_path, spans, targets, fps)
        return out
    except Exception:
        return _iter_video_sampled_av_sequential(video_path, spans, targets, fps)


def _iter_video_sampled_cv2(
    video_path: Path,
    spans: list[tuple[int, float, float, int]],
    targets: dict[int, set[int]],
    fps: float,
) -> dict[int, list[dict[str, Any]]] | None:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    out: dict[int, list[dict[str, Any]]] = {ep: [] for ep, *_ in spans}
    ep_rel_count: dict[int, int] = {ep: 0 for ep, *_ in spans}
    span_i = 0
    frame_num = 0
    decoded_any = False
    try:
        while True:
            if not cap.grab():
                break
            t = frame_num / fps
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
                ok, bgr = cap.retrieve()
                if not ok or bgr is None or bgr.size == 0:
                    continue
                decoded_any = True
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rec = frame_imaging_metrics(rgb)
                rec["frame_index"] = rel_idx
                out[ep].append(rec)
    finally:
        cap.release()
    if frame_num == 0 or (any(targets.values()) and not decoded_any):
        return None
    return out


def _iter_video_sampled_ffmpeg(
    video_path: Path,
    spans: list[tuple[int, float, float, int]],
    targets: dict[int, set[int]],
    fps: float,
    video_wh: tuple[int, int] | None = None,
) -> dict[int, list[dict[str, Any]]]:
    w, h = video_wh if video_wh else _probe_video_wh(video_path)
    frame_bytes = w * h * 3
    cmd = [
        _find_ffmpeg(),
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    out: dict[int, list[dict[str, Any]]] = {ep: [] for ep, *_ in spans}
    ep_rel_count: dict[int, int] = {ep: 0 for ep, *_ in spans}
    span_i = 0
    frame_num = 0
    early_stop = False
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    stderr_bytes = b""
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            t = frame_num / fps
            frame_num += 1
            while span_i < len(spans) and t >= spans[span_i][2] - 1e-6:
                span_i += 1
            if span_i >= len(spans):
                early_stop = True
                break
            ep, start, _, ep_len = spans[span_i]
            if t < start - 1e-6:
                continue
            rel_idx = ep_rel_count[ep]
            ep_rel_count[ep] = rel_idx + 1
            if rel_idx >= ep_len:
                continue
            if rel_idx in targets[ep]:
                rgb = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
                rec = frame_imaging_metrics(rgb)
                rec["frame_index"] = rel_idx
                out[ep].append(rec)
    finally:
        proc.stdout.close()
        if proc.poll() is None and early_stop:
            proc.terminate()
        stderr_bytes = proc.stderr.read()
        proc.stderr.close()
        proc.wait()
    if not early_stop and proc.returncode != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()[:200]
        raise RuntimeError(f"ffmpeg exited {proc.returncode} on {video_path}: {err_msg}")
    if frame_num == 0 and spans:
        raise RuntimeError(f"ffmpeg decoded 0 frames from {video_path}")
    return out


def _scan_video_file_worker(
    args: tuple[
        str,
        str,
        list[tuple[int, float, float, int]],
        float,
        int | None,
        dict[str, Any],
        float,
        str,
        tuple[int, int] | None,
    ],
) -> dict[str, Any]:
    path_str, vkey, raw_spans, fps, frames_per_episode, th, min_bad_frame_ratio, video_backend, video_wh = args
    video_path = Path(path_str)
    spans = _normalize_spans(raw_spans, fps)
    targets = {ep: set(sample_frame_indices(length, frames_per_episode)) for ep, _, _, length in spans}

    try:
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video file: {video_path}")
        records_by_ep: dict[int, list[dict[str, Any]]] | None = None
        if video_backend == "av":
            records_by_ep = _iter_video_sampled_av(video_path, spans, targets, fps)
        elif video_backend == "cv2":
            records_by_ep = _iter_video_sampled_cv2(video_path, spans, targets, fps)
            if records_by_ep is None:
                raise RuntimeError(f"cv2 could not decode {video_path}")
        elif video_backend == "ffmpeg":
            records_by_ep = _iter_video_sampled_ffmpeg(video_path, spans, targets, fps, video_wh=video_wh)
        elif video_backend == "auto":
            last_exc: Exception | None = None
            if importlib.util.find_spec("av") is not None:
                try:
                    records_by_ep = _iter_video_sampled_av(video_path, spans, targets, fps)
                except Exception as exc:
                    last_exc = exc
                    records_by_ep = None
            if records_by_ep is None and importlib.util.find_spec("cv2") is not None:
                try:
                    records_by_ep = _iter_video_sampled_cv2(video_path, spans, targets, fps)
                except Exception as exc:
                    last_exc = exc
                    records_by_ep = None
            if records_by_ep is None:
                try:
                    records_by_ep = _iter_video_sampled_ffmpeg(video_path, spans, targets, fps, video_wh=video_wh)
                except Exception as exc:
                    if last_exc is not None:
                        raise RuntimeError(f"All backends failed (av/cv2: {last_exc}; ffmpeg: {exc})") from exc
                    raise
        else:
            raise ValueError(f"Unknown video_backend: {video_backend!r}")
    except Exception as exc:
        err_summary = _aggregate_camera_metrics_resolved(
            [], th=th, min_bad_frame_ratio=min_bad_frame_ratio, decode_errors=1
        )
        err_summary["error"] = f"{type(exc).__name__}: {exc}"[:240]
        return {"video_key": vkey, "episodes": {ep: err_summary for ep, *_ in spans}}

    episodes_out: dict[int, dict[str, Any]] = {}
    for ep, _, _, _ in spans:
        recs = records_by_ep.get(ep) or []
        decode_errs = max(0, len(targets[ep]) - len(recs))
        episodes_out[ep] = _aggregate_camera_metrics_resolved(
            recs,
            th=th,
            min_bad_frame_ratio=min_bad_frame_ratio,
            decode_errors=decode_errs,
        )
    return {"video_key": vkey, "episodes": episodes_out}


def _extract_lerobot_frame_av(video_path: Path, target_ts: float, fps: float) -> np.ndarray | None:
    import av

    def _scan_from(use_seek: bool) -> np.ndarray | None:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if use_seek and stream.time_base:
                seek_ts = int(max(0.0, target_ts - 0.5) / float(stream.time_base))
                if seek_ts > 0:
                    container.seek(seek_ts, stream=stream, backward=True)
            best = None
            frame_num = 0
            for frame in container.decode(stream):
                t = (
                    float(frame.pts * stream.time_base)
                    if (frame.pts is not None and stream.time_base is not None)
                    else (frame_num / fps)
                )
                frame_num += 1
                best = frame
                if t >= target_ts - 0.5 / fps:
                    return frame.to_ndarray(format="rgb24")
            return best.to_ndarray(format="rgb24") if best is not None else None

    try:
        return _scan_from(use_seek=True)
    except Exception:
        return _scan_from(use_seek=False)


def _extract_lerobot_frame(
    video_path: Path,
    from_ts: float,
    rel_frame_idx: int,
    fps: float,
    *,
    video_backend: str = "auto",
    video_wh: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Extract a single RGB frame at `(from_ts + rel_frame_idx / fps)` from a LeRobot v3 MP4."""
    target_ts = max(0.0, float(from_ts) + float(rel_frame_idx) / float(fps))
    target_frame = max(0, round(target_ts * float(fps)))

    if video_backend in ("auto", "av"):
        if importlib.util.find_spec("av") is not None:
            try:
                rgb = _extract_lerobot_frame_av(video_path, target_ts, fps)
                if rgb is not None or video_backend == "av":
                    return rgb
            except Exception:
                if video_backend == "av":
                    return None
        elif video_backend == "av":
            return None

    if video_backend in ("auto", "cv2"):
        if importlib.util.find_spec("cv2") is not None:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_frame))
                    ok, bgr = cap.read()
                    if ok and bgr is not None and bgr.size > 0:
                        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                finally:
                    cap.release()
        if video_backend == "cv2":
            return None

    w, h = video_wh if video_wh else _probe_video_wh(video_path)
    cmd = [
        _find_ffmpeg(),
        "-loglevel",
        "error",
        "-ss",
        f"{target_ts:.6f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    frame_bytes = w * h * 3
    if res.returncode != 0 or len(res.stdout) < frame_bytes:
        return None
    return np.frombuffer(res.stdout[:frame_bytes], dtype=np.uint8).reshape(h, w, 3).copy()


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    pcts = np.percentile(arr, _DISTRIBUTION_PERCENTILES)
    out = {f"p{p}": round(float(v), 4) for p, v in zip(_DISTRIBUTION_PERCENTILES, pcts)}
    out["min"] = round(float(arr.min()), 4)
    out["max"] = round(float(arr.max()), 4)
    out["mean"] = round(float(arr.mean()), 4)
    return out


def _compute_distributions(
    episode_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, float]]]]:
    """Compute dataset-wide worst-across-cameras and per-camera metric percentile distributions."""
    overall_vals: dict[str, list[float]] = {
        "luma_mean_min": [],
        "luma_mean_max": [],
        "luma_p99_max": [],
        "white_clip_max": [],
        "roi_white_clip_max": [],
        "ceil_clip_6_max": [],
        "sobel_mean_min": [],
        "black_clip_max": [],
        "dynamic_range_min": [],
        "luma_std_min": [],
        "sharpness_min": [],
        "sharpness_norm_min": [],
        "laplacian_var_median": [],
        "noise_sigma_median": [],
    }
    per_cam_vals: dict[str, dict[str, list[float]]] = {}

    for rec in episode_records:
        cams = {c: m for c, m in (rec.get("cameras") or {}).items() if int(m.get("frames_sampled", 0)) > 0}
        if not cams:
            continue
        overall_vals["luma_mean_min"].append(min(float(m["luma_mean_median"]) for m in cams.values()))
        overall_vals["luma_mean_max"].append(max(float(m["luma_mean_median"]) for m in cams.values()))
        overall_vals["luma_p99_max"].append(max(float(m.get("luma_p99_median", 0.0)) for m in cams.values()))
        overall_vals["white_clip_max"].append(max(float(m["white_clip_median"]) for m in cams.values()))
        overall_vals["roi_white_clip_max"].append(
            max(float(m.get("roi_white_clip_median", m["white_clip_median"])) for m in cams.values())
        )
        overall_vals["ceil_clip_6_max"].append(max(float(m.get("ceil_clip_6_median", 0.0)) for m in cams.values()))
        overall_vals["sobel_mean_min"].append(min(float(m.get("sobel_mean_median", 0.0)) for m in cams.values()))
        overall_vals["black_clip_max"].append(max(float(m["black_clip_median"]) for m in cams.values()))
        overall_vals["dynamic_range_min"].append(min(float(m["dynamic_range_median"]) for m in cams.values()))
        overall_vals["luma_std_min"].append(min(float(m["luma_std_median"]) for m in cams.values()))
        overall_vals["sharpness_min"].append(min(float(m["sharpness_median"]) for m in cams.values()))
        overall_vals["sharpness_norm_min"].append(min(float(m["sharpness_norm_median"]) for m in cams.values()))
        overall_vals["laplacian_var_median"].append(min(float(m["laplacian_var_median"]) for m in cams.values()))
        overall_vals["noise_sigma_median"].append(max(float(m["noise_sigma_median"]) for m in cams.values()))

        for cam, m in cams.items():
            bucket = per_cam_vals.setdefault(
                cam,
                {
                    "luma_mean_median": [],
                    "luma_p99_median": [],
                    "white_clip_median": [],
                    "roi_white_clip_median": [],
                    "ceil_clip_6_median": [],
                    "sobel_mean_median": [],
                    "black_clip_median": [],
                    "dynamic_range_median": [],
                    "luma_std_median": [],
                    "sharpness_median": [],
                    "sharpness_norm_median": [],
                    "laplacian_var_median": [],
                    "noise_sigma_median": [],
                },
            )
            for k in bucket:
                bucket[k].append(float(m.get(k, 0.0)))

    overall = {k: _percentiles(v) for k, v in overall_vals.items() if v}
    per_cam = {cam: {k: _percentiles(v) for k, v in stats.items() if v} for cam, stats in sorted(per_cam_vals.items())}
    return overall, per_cam


def _episode_category_candidate(
    rec: dict[str, Any],
    kind: str,
    camera_mode: str,
    *,
    is_flagged: bool = False,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
) -> tuple[float, str, dict[str, Any], dict[str, Any]] | None:
    """Return `(margin, camera_name, worst_frame_info, deciding_frame_info)` for ranking an episode along `kind`."""
    candidates: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
    flagged_cams: set[str] = set()
    if is_flagged:
        for r in rec.get("reasons") or ():
            if reason_kind(r) == kind and ":" in r:
                flagged_cams.add(r.split(":", 1)[0].strip())
    for cam, m in sorted((rec.get("cameras") or {}).items()):
        if wrist_safe and _is_wrist_camera(cam) and kind in _WRIST_SAFE_SKIP_KINDS:
            continue
        margin = (m.get("margins") or {}).get(kind)
        wf = (m.get("worst_frames") or {}).get(kind)
        df = (m.get("deciding_frames") or {}).get(kind) or wf
        if margin is not None and wf is not None and df is not None:
            candidates.append((float(margin), cam, wf, df))
    if not candidates:
        return None
    if is_flagged and flagged_cams:
        failing = [c for c in candidates if c[1] in flagged_cams]
        if failing:
            candidates = failing
    if camera_mode == "all":
        return min(candidates, key=lambda x: x[0])
    return max(candidates, key=lambda x: x[0])


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "cam"


def export_boundary_samples(
    export_dir: Path,
    dataset_name: str,
    episode_records: list[dict[str, Any]],
    frame_loader,
    *,
    thresholds: dict[str, Any],
    camera_mode: str = DEFAULT_CAMERA_MODE,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
    samples_per_bucket: int = 6,
) -> dict[str, Any]:
    """Export worst-flagged, borderline-flagged, and borderline-clean sample frames plus manifest.json & index.html."""
    if samples_per_bucket <= 0:
        raise ValueError(f"samples_per_bucket must be positive, got {samples_per_bucket}")

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "thresholds": thresholds,
        "camera_mode": camera_mode,
        "wrist_safe": wrist_safe,
        "samples_per_bucket": int(samples_per_bucket),
        "categories": {},
    }

    for kind in DEFECT_KINDS:
        flagged_items: list[tuple[float, dict[str, Any], str, dict[str, Any], dict[str, Any]]] = []
        clean_items: list[tuple[float, dict[str, Any], str, dict[str, Any], dict[str, Any]]] = []
        for rec in episode_records:
            has_kind = any(reason_kind(r) == kind for r in rec.get("reasons") or ())
            if has_kind:
                cand = _episode_category_candidate(rec, kind, camera_mode, is_flagged=True, wrist_safe=wrist_safe)
                if cand is not None:
                    margin, cam, wf, df = cand
                    flagged_items.append((margin, rec, cam, wf, df))
            elif not rec.get("reasons"):
                cand = _episode_category_candidate(rec, kind, camera_mode, is_flagged=False, wrist_safe=wrist_safe)
                if cand is not None:
                    margin, cam, wf, df = cand
                    clean_items.append((margin, rec, cam, wf, df))

        if not flagged_items and not clean_items:
            continue

        flagged_worst = sorted(flagged_items, key=lambda x: x[0], reverse=True)[:samples_per_bucket]
        borderline_flagged = sorted(flagged_items, key=lambda x: abs(x[0]))[:samples_per_bucket]
        # Clean items have margin <= 0 (closest to threshold = largest margin, i.e., closest to 0 from below).
        borderline_clean = sorted(clean_items, key=lambda x: x[0], reverse=True)[:samples_per_bucket]

        buckets = {
            "flagged": (flagged_worst, False),
            "borderline_flagged": (borderline_flagged, True),
            "borderline_clean": (borderline_clean, True),
        }
        cat_manifest: dict[str, list[dict[str, Any]]] = {}
        for bucket_name, (items, use_deciding) in buckets.items():
            saved: list[dict[str, Any]] = []
            for rank, (margin, rec, cam, wf, df) in enumerate(items):
                chosen_frame = df if use_deciding else wf
                ep_idx = int(rec["episode_index"])
                fidx = int(chosen_frame["frame_index"])
                rgb = frame_loader(rec, cam, fidx)
                if rgb is None:
                    continue
                rel_path = Path(kind) / bucket_name / f"{rank:02d}_ep{ep_idx:06d}_{_safe_slug(cam)}_f{fidx:05d}.png"
                _save_rgb_png(rgb, export_dir / rel_path)
                saved.append(
                    {
                        "rank": rank,
                        "episode_index": ep_idx,
                        "camera": cam,
                        "frame_index": fidx,
                        "margin": round(float(margin), 5),
                        "image": str(rel_path).replace("\\", "/"),
                        "metrics": chosen_frame,
                        "reasons": rec.get("reasons") or [],
                        **{k: rec[k] for k in ("raw", "layout_seed", "layout_id", "env_cfg") if rec.get(k) is not None},
                    }
                )
            cat_manifest[bucket_name] = saved
        manifest["categories"][kind] = cat_manifest

    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (export_dir / "index.html").write_text(_render_review_html(manifest))
    return manifest


def _render_review_html(manifest: dict[str, Any]) -> str:
    title = html.escape(f"Imaging Quality Review — {manifest['dataset']}")
    th_json = html.escape(json.dumps(manifest["thresholds"], indent=2))
    sections: list[str] = []
    bucket_labels = (
        ("flagged", "Worst Flagged"),
        ("borderline_flagged", "Borderline Flagged (just over threshold)"),
        ("borderline_clean", "Borderline Clean (just under threshold)"),
    )
    for kind, buckets in manifest["categories"].items():
        blocks: list[str] = []
        for bkey, blabel in bucket_labels:
            cards: list[str] = []
            for item in buckets.get(bkey) or ():
                m = item["metrics"]
                cam_esc = html.escape(str(item["camera"]))
                frame_margin = m.get("margin")
                margin_str = f"margin={item['margin']:+.3f}"
                if frame_margin is not None and abs(float(frame_margin) - float(item["margin"])) > 1e-4:
                    margin_str = f"ep_margin={item['margin']:+.3f} (frame={float(frame_margin):+.3f})"
                roi_w = m.get("roi_white_clip_frac", m["white_clip_frac"])
                cc6 = m.get("ceil_clip_6", 0.0)
                sobel = m.get("sobel_mean", 0.0)
                p99 = m.get("luma_p99", 0.0)
                caption = (
                    f"ep {item['episode_index']} · {cam_esc} · f{item['frame_index']}<br>"
                    f"{margin_str} · Y={m['luma_mean']:.1f} · std={m['luma_std']:.1f} · "
                    f"p99={p99:.1f} · DR={m['dynamic_range']:.1f}<br>"
                    f"W={m['white_clip_frac']:.3f} · ROI={roi_w:.3f} · cc6={cc6:.3f} · sobel={sobel:.1f}<br>"
                    f"B={m['black_clip_frac']:.3f} · sharp={m['sharpness']:.1f} ({m['sharpness_norm']:.4f})"
                )
                img_src = html.escape(item["image"])
                cards.append(
                    f'<figure class="card"><img src="{img_src}" loading="lazy">'
                    f"<figcaption>{caption}</figcaption></figure>"
                )
            grid = "".join(cards) if cards else '<p class="empty">No samples in this bucket.</p>'
            blocks.append(f"<h3>{html.escape(blabel)} ({len(cards)})</h3><div class='grid'>{grid}</div>")
        sections.append(f"<section><h2>{html.escape(kind)}</h2>{''.join(blocks)}</section>")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, sans-serif;
    margin: 20px; background: #14161a; color: #e8ecf2;
  }}
  h1 {{ margin-top: 0; }}
  h2 {{
    border-bottom: 1px solid #2e3440; padding-bottom: 6px;
    margin-top: 28px; text-transform: uppercase; font-size: 16px;
  }}
  h3 {{ font-size: 13px; color: #a7b4c8; margin: 14px 0 8px; }}
  pre {{ background: #1c2026; padding: 10px 14px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }}
  .card {{ margin: 0; background: #1c2026; border: 1px solid #2e3440; border-radius: 6px; overflow: hidden; }}
  .card img {{ width: 100%; display: block; background: #000; }}
  .card figcaption {{
    padding: 8px; font-size: 11px; line-height: 1.45;
    color: #cbd5e1; font-family: ui-monospace, monospace;
  }}
  .empty {{ color: #7c8799; font-size: 12px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<pre>{th_json}</pre>
{"".join(sections)}
</body>
</html>
"""


def _build_report(
    *,
    dataset_name: str,
    source_type: str,
    fps: float | None,
    camera_keys: list[str],
    thresholds: dict[str, Any],
    episode_records: list[dict[str, Any]],
    top_k: int,
    prefilter_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    flagged: list[dict[str, Any]] = []
    by_reason: Counter[str] = Counter()
    by_camera: Counter[str] = Counter()

    for rec in episode_records:
        reasons = rec.get("reasons") or []
        if not reasons:
            continue
        for kind in {reason_kind(r) for r in reasons}:
            by_reason[kind] += 1
        for r in reasons:
            cam_tok = r.split(":", 1)[0].strip()
            if cam_tok:
                by_camera[cam_tok] += 1
        cams = {c: m for c, m in (rec.get("cameras") or {}).items() if int(m.get("frames_sampled", 0)) > 0}
        max_margin = max(
            (float(mv) for m in cams.values() for mv in (m.get("margins") or {}).values() if mv is not None),
            default=0.0,
        )
        entry: dict[str, Any] = {
            "episode_index": int(rec["episode_index"]),
            "frames": int(rec.get("frames") or 0),
            "reasons": reasons,
            "max_margin": round(max_margin, 5),
            "white_clip_max": round(max((float(m["white_clip_median"]) for m in cams.values()), default=0.0), 5),
            "roi_white_clip_max": round(
                max(
                    (float(m.get("roi_white_clip_median", m["white_clip_median"])) for m in cams.values()), default=0.0
                ),
                5,
            ),
            "ceil_clip_6_max": round(
                max((float(m.get("ceil_clip_6_median", 0.0)) for m in cams.values()), default=0.0), 5
            ),
            "sobel_mean_min": round(
                min((float(m.get("sobel_mean_median", 0.0)) for m in cams.values()), default=0.0), 3
            ),
            "black_clip_max": round(max((float(m["black_clip_median"]) for m in cams.values()), default=0.0), 5),
            "luma_mean_min": round(min((float(m["luma_mean_median"]) for m in cams.values()), default=0.0), 3),
            "luma_mean_max": round(max((float(m["luma_mean_median"]) for m in cams.values()), default=0.0), 3),
            "luma_std_min": round(min((float(m["luma_std_median"]) for m in cams.values()), default=0.0), 3),
            "dynamic_range_min": round(min((float(m["dynamic_range_median"]) for m in cams.values()), default=0.0), 3),
            "sharpness_min": round(min((float(m["sharpness_median"]) for m in cams.values()), default=0.0), 3),
            "sharpness_norm_min": round(
                min((float(m["sharpness_norm_median"]) for m in cams.values()), default=0.0), 5
            ),
        }
        for extra in ("raw", "layout_seed", "layout_id", "env_cfg"):
            if rec.get(extra) is not None:
                entry[extra] = rec[extra]
        flagged.append(entry)

    total = len(episode_records)
    excluded = [item["episode_index"] for item in flagged]
    top_offenders = sorted(flagged, key=lambda x: (x["max_margin"], len(x["reasons"])), reverse=True)[:top_k]
    overall_dist, per_cam_dist = _compute_distributions(episode_records)

    report: dict[str, Any] = {
        "dataset": dataset_name,
        "source_type": source_type,
        "episodes": total,
        "fps": fps,
        "cameras": sorted(camera_keys),
        "thresholds": thresholds,
        "imaging_episodes": len(flagged),
        "clean_episodes": total - len(flagged),
        "imaging_rate": round(len(flagged) / total, 5) if total else 0.0,
        "by_reason": dict(sorted(by_reason.items())),
        "by_camera": dict(sorted(by_camera.items())),
        "metric_distributions": overall_dist,
        "per_camera_distributions": per_cam_dist,
        "excluded_episode_indices": excluded,
        "top_offenders": top_offenders,
        "flagged": flagged,
    }
    if prefilter_meta is not None:
        report["prefilter"] = prefilter_meta
    if source_type == "raw_hdf5":
        report["excluded_episode_paths"] = [item["raw"] for item in flagged if "raw" in item]
    return report


def scan_lerobot(
    root: Path,
    *,
    cameras: str | list[str] | tuple[str, ...] | set[str] | None = None,
    frames_per_episode: int | None = DEFAULT_FRAMES_PER_EPISODE,
    camera_mode: str = DEFAULT_CAMERA_MODE,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
    parquet_prefilter: bool = False,
    workers: int = 1,
    top_k: int = 20,
    video_backend: str = "auto",
    export_samples: Path | None = None,
    samples_per_bucket: int = 6,
) -> dict[str, Any]:
    """Scan an exported LeRobot v3 dataset's RGB videos for imaging defects and return an exclusion report."""
    import pyarrow.parquet as pq

    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    _validate_resolved_thresholds(th, min_bad_frame_ratio=min_bad_frame_ratio, camera_mode=camera_mode)

    if frames_per_episode is not None and frames_per_episode < 0:
        raise ValueError(f"frames_per_episode must be >= 0 or None, got {frames_per_episode}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if video_backend not in ("auto", "av", "cv2", "ffmpeg"):
        raise ValueError(f"Unknown video_backend: {video_backend!r}")

    root = Path(root)
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot v3 metadata: {info_path}")
    info = json.loads(info_path.read_text())
    fps = float(info.get("fps", 30))
    if fps <= 0:
        raise ValueError(f"fps in {info_path} must be positive, got {fps}")
    video_path_tpl = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")

    feats = info.get("features") or {}
    all_rgb_video_keys: list[str] = []
    all_video_shapes: dict[str, tuple[int, int] | None] = {}
    for vkey, feat in sorted(feats.items()):
        if not isinstance(feat, dict) or feat.get("dtype") != "video":
            continue
        if _is_depth_key(vkey):
            continue
        shape = feat.get("shape") or []
        if len(shape) == 3 and (shape[0] == 1 or shape[2] == 1):
            continue
        all_rgb_video_keys.append(vkey)
        wh = None
        if len(shape) == 3:
            if shape[0] == 3:
                wh = (int(shape[2]), int(shape[1]))
            elif shape[2] == 3:
                wh = (int(shape[1]), int(shape[0]))
        all_video_shapes[vkey] = wh

    video_keys = _select_cameras(all_rgb_video_keys, cameras, source_desc=str(info_path))
    video_shapes = {k: all_video_shapes[k] for k in video_keys}

    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No episode parquet files under {root / 'meta' / 'episodes'}")

    cam_filter = _parse_camera_filter(cameras)
    thresholds_meta = {
        **th,
        "min_bad_frame_ratio": min_bad_frame_ratio,
        "frames_per_episode": frames_per_episode,
        "camera_mode": camera_mode,
        "cameras": sorted(cam_filter) if cam_filter else None,
        "selected_cameras": list(video_keys),
        "wrist_safe": wrist_safe,
        "parquet_prefilter": parquet_prefilter,
    }

    ep_lengths: dict[int, int] = {}
    by_vkey_file: dict[tuple[str, str], list[tuple[int, float, float, int]]] = {}
    ep_video_loc: dict[tuple[int, str], tuple[Path, float]] = {}
    missing_video_links: list[tuple[int, str]] = []
    prefiltered_clean_pairs: list[tuple[int, str]] = []
    candidate_episodes: set[int] = set()

    _stat_suffixes = ("mean", "q10", "q50", "q90", "q99")

    for pq_path in ep_files:
        schema_names = set(pq.read_schema(pq_path).names)
        cols = ["episode_index"]
        if "length" in schema_names:
            cols.append("length")
        vkey_has_stats: dict[str, bool] = {}
        for vkey in video_keys:
            for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                col = f"videos/{vkey}/{suffix}"
                if col in schema_names:
                    cols.append(col)
            if parquet_prefilter:
                stat_cols = [f"stats/{vkey}/{s}" for s in _stat_suffixes]
                has_all = all(c in schema_names for c in stat_cols)
                vkey_has_stats[vkey] = has_all
                if has_all:
                    cols.extend(stat_cols)

        table = pq.read_table(pq_path, columns=cols)
        ep_col = table["episode_index"].to_pylist()
        len_col = table["length"].to_pylist() if "length" in table.column_names else [0] * len(ep_col)
        stat_py: dict[tuple[str, str], list[Any]] = {}
        if parquet_prefilter:
            for vkey in video_keys:
                if vkey_has_stats.get(vkey):
                    for s in _stat_suffixes:
                        stat_py[(vkey, s)] = table[f"stats/{vkey}/{s}"].to_pylist()

        for row_idx, ep_raw in enumerate(ep_col):
            ep = int(ep_raw)
            length = int(len_col[row_idx] or 0)
            ep_lengths[ep] = length

            row_candidates: dict[str, bool] = {}
            for vkey in video_keys:
                if parquet_prefilter and vkey_has_stats.get(vkey):
                    check_under = _kind_enabled("underexposed", th) and not (wrist_safe and _is_wrist_camera(vkey))
                    is_cand = parquet_episode_is_candidate(
                        _stats_rgb_to_luma(stat_py[(vkey, "mean")][row_idx]),
                        _stats_rgb_to_luma(stat_py[(vkey, "q10")][row_idx]),
                        _stats_rgb_to_luma(stat_py[(vkey, "q50")][row_idx]),
                        _stats_rgb_to_luma(stat_py[(vkey, "q90")][row_idx]),
                        _stats_rgb_to_luma(stat_py[(vkey, "q99")][row_idx]),
                        check_underexposed=check_under,
                    )
                else:
                    is_cand = True
                row_candidates[vkey] = is_cand

            # Under camera_mode="all", if ANY camera is cleanly skipped by prefilter, the episode cannot fail "all".
            if parquet_prefilter and camera_mode == "all" and not all(row_candidates.values()):
                for vkey in video_keys:
                    prefiltered_clean_pairs.append((ep, vkey))
                continue

            for vkey in video_keys:
                if parquet_prefilter and not row_candidates[vkey]:
                    prefiltered_clean_pairs.append((ep, vkey))
                    continue
                candidate_episodes.add(ep)
                c_col = f"videos/{vkey}/chunk_index"
                f_col = f"videos/{vkey}/file_index"
                from_col = f"videos/{vkey}/from_timestamp"
                to_col = f"videos/{vkey}/to_timestamp"
                if any(col not in table.column_names for col in (c_col, f_col, from_col, to_col)):
                    missing_video_links.append((ep, vkey))
                    continue
                c_val = table[c_col][row_idx].as_py()
                f_val = table[f_col][row_idx].as_py()
                from_val = table[from_col][row_idx].as_py()
                to_val = table[to_col][row_idx].as_py()
                if c_val is None or f_val is None or from_val is None or to_val is None:
                    missing_video_links.append((ep, vkey))
                    continue
                from_ts = float(from_val)
                to_ts = float(to_val)
                vpath = root / video_path_tpl.format(video_key=vkey, chunk_index=int(c_val), file_index=int(f_val))
                by_vkey_file.setdefault((vkey, str(vpath)), []).append((ep, from_ts, to_ts, length))
                ep_video_loc[(ep, vkey)] = (vpath, from_ts)

    vjobs = [
        (
            vpath_str,
            vkey,
            spans,
            fps,
            frames_per_episode,
            th,
            min_bad_frame_ratio,
            video_backend,
            video_shapes.get(vkey),
        )
        for (vkey, vpath_str), spans in sorted(by_vkey_file.items())
    ]

    per_ep_cams: dict[int, dict[str, dict[str, Any]]] = {ep: {} for ep in sorted(ep_lengths)}
    for ep, vkey in prefiltered_clean_pairs:
        per_ep_cams.setdefault(ep, {})[vkey] = _prefiltered_clean_summary()
    for ep, vkey in missing_video_links:
        err_summary = _aggregate_camera_metrics_resolved(
            [], th=th, min_bad_frame_ratio=min_bad_frame_ratio, decode_errors=1
        )
        err_summary["error"] = "Missing video metadata link (chunk_index/file_index/timestamp)"
        per_ep_cams.setdefault(ep, {})[vkey] = err_summary
    if workers > 1 and len(vjobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(vjobs))) as pool:
            results = list(pool.map(_scan_video_file_worker, vjobs))
    else:
        results = [_scan_video_file_worker(job) for job in vjobs]

    for res in results:
        vkey = res["video_key"]
        for ep, cam_summary in res["episodes"].items():
            per_ep_cams.setdefault(ep, {})[vkey] = cam_summary

    episode_records: list[dict[str, Any]] = []
    for ep in sorted(ep_lengths):
        cams = per_ep_cams.get(ep) or {}
        reasons = _imaging_reasons_resolved(
            cams,
            camera_mode=camera_mode,
            th=th,
            min_bad_frame_ratio=min_bad_frame_ratio,
            wrist_safe=wrist_safe,
        )
        episode_records.append(
            {
                "episode_index": ep,
                "frames": ep_lengths[ep],
                "cameras": cams,
                "reasons": reasons,
            }
        )

    prefilter_meta = (
        {
            "enabled": True,
            "episodes_total": len(ep_lengths),
            "episodes_candidates": len(candidate_episodes),
            "episodes_skipped": len(ep_lengths) - len(candidate_episodes),
            "note": (
                "Parquet pre-filter targets overexposure, dimmed whiteout, and underexposure candidates; "
                "blur and decode_error on skipped episodes are not evaluated."
            ),
        }
        if parquet_prefilter
        else None
    )

    report = _build_report(
        dataset_name=root.name,
        source_type="lerobot_v3",
        fps=fps,
        camera_keys=video_keys,
        thresholds=thresholds_meta,
        episode_records=episode_records,
        top_k=top_k,
        prefilter_meta=prefilter_meta,
    )

    if export_samples is not None:

        def _load_frame(rec: dict[str, Any], cam: str, fidx: int) -> np.ndarray | None:
            loc = ep_video_loc.get((int(rec["episode_index"]), cam))
            if loc is None:
                return None
            vpath, from_ts = loc
            return _extract_lerobot_frame(
                vpath, from_ts, fidx, fps, video_backend=video_backend, video_wh=video_shapes.get(cam)
            )

        manifest = export_boundary_samples(
            export_samples,
            root.name,
            episode_records,
            _load_frame,
            thresholds=thresholds_meta,
            camera_mode=camera_mode,
            wrist_safe=wrist_safe,
            samples_per_bucket=samples_per_bucket,
        )
        report["samples_dir"] = str(Path(export_samples))
        report["samples_exported"] = sum(
            len(items) for buckets in manifest["categories"].values() for items in buckets.values()
        )

    return report


def _discover_raw_episodes(raw_dirs: list[Path], *, accepted_only: bool) -> list[tuple[Path, dict[str, Any] | None]]:
    found: list[tuple[Path, dict[str, Any] | None]] = []
    seen: set[Path] = set()
    for raw_dir in raw_dirs:
        raw_dir = Path(raw_dir)
        if not raw_dir.exists():
            raise FileNotFoundError(f"Raw directory not found: {raw_dir}")
        candidates = sorted(raw_dir.glob("seed*/episode_*.hdf5"))
        if not candidates:
            candidates = sorted(raw_dir.glob("episode_*.hdf5"))
        if not candidates and (raw_dir / "raw").is_dir():
            candidates = sorted((raw_dir / "raw").glob("seed*/episode_*.hdf5"))
        for hdf5_path in candidates:
            resolved = hdf5_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            sidecar = hdf5_path.with_suffix(".json")
            quality = json.loads(sidecar.read_text()) if sidecar.is_file() else None
            if accepted_only and quality is not None and not quality.get("accepted"):
                continue
            found.append((hdf5_path, quality))
    return found


def scan_raw(
    raw_dirs: Path | list[Path],
    *,
    cameras: str | list[str] | tuple[str, ...] | set[str] | None = None,
    frames_per_episode: int | None = DEFAULT_FRAMES_PER_EPISODE,
    camera_mode: str = DEFAULT_CAMERA_MODE,
    preset: str = DEFAULT_PRESET,
    whiteout_rules: Any = _UNSET,
    max_white_clip: Any = _UNSET,
    max_luma_mean: Any = _UNSET,
    dimmed_min_p99: Any = _UNSET,
    dimmed_min_ceil_clip: Any = _UNSET,
    dimmed_max_luma_std: Any = _UNSET,
    dimmed_max_sobel: Any = _UNSET,
    max_black_clip: Any = _UNSET,
    min_luma_mean: Any = _UNSET,
    min_dynamic_range: Any = _UNSET,
    min_luma_std: Any = _UNSET,
    min_sharpness: Any = _UNSET,
    min_sharpness_norm: Any = _UNSET,
    min_bad_frame_ratio: float = DEFAULT_MIN_BAD_FRAME_RATIO,
    wrist_safe: bool = DEFAULT_WRIST_SAFE,
    accepted_only: bool = True,
    workers: int = 1,
    top_k: int = 20,
    export_samples: Path | None = None,
    samples_per_bucket: int = 6,
) -> dict[str, Any]:
    """Scan raw trajectory HDF5 episodes across one or more run/seed directories and return a structured report."""
    th = resolve_thresholds(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    _validate_resolved_thresholds(th, min_bad_frame_ratio=min_bad_frame_ratio, camera_mode=camera_mode)
    if frames_per_episode is not None and frames_per_episode < 0:
        raise ValueError(f"frames_per_episode must be >= 0 or None, got {frames_per_episode}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    dirs = [Path(raw_dirs)] if isinstance(raw_dirs, Path | str) else [Path(d) for d in raw_dirs]
    if not dirs:
        raise ValueError("raw_dirs must be non-empty")
    episodes = _discover_raw_episodes(dirs, accepted_only=accepted_only)
    dataset_name = dirs[0].name if len(dirs) == 1 else f"{dirs[0].name}+{len(dirs) - 1}"

    cam_filter = _parse_camera_filter(cameras)
    opts = dict(
        cameras=cameras,
        frames_per_episode=frames_per_episode,
        camera_mode=camera_mode,
        preset=preset,
        whiteout_rules=th["whiteout_rules"],
        max_white_clip=th["max_white_clip"],
        max_luma_mean=th["max_luma_mean"],
        dimmed_min_p99=th["dimmed_min_p99"],
        dimmed_min_ceil_clip=th["dimmed_min_ceil_clip"],
        dimmed_max_luma_std=th["dimmed_max_luma_std"],
        dimmed_max_sobel=th["dimmed_max_sobel"],
        max_black_clip=th["max_black_clip"],
        min_luma_mean=th["min_luma_mean"],
        min_dynamic_range=th["min_dynamic_range"],
        min_luma_std=th["min_luma_std"],
        min_sharpness=th["min_sharpness"],
        min_sharpness_norm=th["min_sharpness_norm"],
        min_bad_frame_ratio=min_bad_frame_ratio,
        wrist_safe=wrist_safe,
    )
    tasks = [(idx, path, quality, opts) for idx, (path, quality) in enumerate(episodes)]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            episode_records = list(pool.map(_scan_hdf5_worker, tasks))
    else:
        episode_records = [_scan_hdf5_worker(t) for t in tasks]

    fps_vals = [float(q["fps"]) for _, q in episodes if q and q.get("fps")]
    fps = fps_vals[0] if fps_vals else None
    camera_keys = sorted({cam for rec in episode_records for cam in (rec.get("cameras") or {})})
    thresholds_meta = {
        **th,
        "min_bad_frame_ratio": min_bad_frame_ratio,
        "frames_per_episode": frames_per_episode,
        "camera_mode": camera_mode,
        "cameras": sorted(cam_filter) if cam_filter else None,
        "selected_cameras": list(camera_keys),
        "wrist_safe": wrist_safe,
        "accepted_only": accepted_only,
    }
    report = _build_report(
        dataset_name=dataset_name,
        source_type="raw_hdf5",
        fps=fps,
        camera_keys=camera_keys,
        thresholds=thresholds_meta,
        episode_records=episode_records,
        top_k=top_k,
    )

    if export_samples is not None:
        import h5py

        def _load_hdf5_frame(rec: dict[str, Any], cam: str, fidx: int) -> np.ndarray | None:
            raw_path = Path(rec["raw"])
            if not raw_path.is_file():
                return None
            try:
                with h5py.File(raw_path, "r") as f:
                    return decode_jpeg_rgb(f[f"vision/{cam}/colors"][fidx])
            except Exception:
                return None

        manifest = export_boundary_samples(
            export_samples,
            dataset_name,
            episode_records,
            _load_hdf5_frame,
            thresholds=thresholds_meta,
            camera_mode=camera_mode,
            wrist_safe=wrist_safe,
            samples_per_bucket=samples_per_bucket,
        )
        report["samples_dir"] = str(Path(export_samples))
        report["samples_exported"] = sum(
            len(items) for buckets in manifest["categories"].values() for items in buckets.values()
        )

    return report


def _coerce_ep_index(value: Any, source: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Boolean value {value!r} is not a valid episode index in {source}")
    if isinstance(value, float):
        raise ValueError(f"Float value {value!r} is not a valid episode index in {source}")
    idx = int(value)
    if idx < 0:
        raise ValueError(f"Negative episode index {idx} is not valid in {source}")
    return idx


def load_excluded_indices(path: Path | str) -> set[int]:
    """Load excluded episode indices from OpenWAM meta/excluded_episodes.json, scan reports, or plain int lists."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        return {_coerce_ep_index(x, path) for x in raw}
    if isinstance(raw, dict):
        for key in ("episode_indices", "excluded_episode_indices", "excluded"):
            if isinstance(raw.get(key), list):
                return {_coerce_ep_index(x, path) for x in raw[key]}
        if isinstance(raw.get("records"), list) and "dropped" in raw:
            raise ValueError(
                f"Unrecognized exclusion list format in {path}: appears to be a pre-export raw-path audit log "
                f"('dropped'/'records'), not an exported LeRobot episode-index list"
            )
    raise ValueError(f"Unrecognized exclusion list format in {path}")


def combine_excluded_indices(*sources: Path | str | set[int] | list[Any] | tuple[Any, ...] | None) -> set[int]:
    """Return the union of episode indices from any combination of exclusion JSON paths and integer collections."""
    out: set[int] = set()
    for src in sources:
        if src is None:
            continue
        if isinstance(src, Path | str):
            out |= load_excluded_indices(src)
        elif isinstance(src, set | list | tuple):
            for item in src:
                if isinstance(item, Path | str):
                    out |= load_excluded_indices(item)
                else:
                    out.add(_coerce_ep_index(item, "exclude"))
        else:
            raise TypeError(f"Unsupported exclusion source type: {type(src).__name__}")
    return out


def _normalize_source_entry(name: str, entry: Any) -> dict[str, Any]:
    if isinstance(entry, dict):
        for key in ("episode_indices", "excluded_episode_indices", "excluded"):
            if isinstance(entry.get(key), list):
                idxs = sorted({_coerce_ep_index(x, name) for x in entry[key]})
                break
        else:
            raise ValueError(
                f"Source entry {name!r} dict must contain 'episode_indices', 'excluded_episode_indices', or 'excluded'"
            )
        meta = {
            k: v
            for k, v in entry.items()
            if k not in ("episode_indices", "excluded_episode_indices", "excluded", "count")
        }
        return {"count": len(idxs), "episode_indices": idxs, **meta}
    if isinstance(entry, Path | str):
        idxs = sorted(load_excluded_indices(entry))
        return {"count": len(idxs), "episode_indices": idxs, "path": str(entry)}
    if isinstance(entry, set | list | tuple):
        idxs = sorted({_coerce_ep_index(x, name) for x in entry})
        return {"count": len(idxs), "episode_indices": idxs}
    raise TypeError(f"Unsupported source entry type for {name!r}: {type(entry).__name__}")


def write_excluded_episodes_manifest(
    out_path: Path | str,
    sources: dict[str, Any],
    *,
    existing_path: Path | str | None = None,
    merge_existing: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write or merge an OpenWAM `meta/excluded_episodes.json` (`{"episode_indices": [...], "sources": ...}`).

    When `merge_existing=True` and an existing manifest exists at `existing_path` (or `out_path`), unrelated source
    entries (e.g. `twitch`, `manual`) are preserved while updated keys in `sources` (e.g. `imaging_quality`) cleanly
    replace their prior entry before recomputing the top-level sorted union `episode_indices`.
    """
    out_file = Path(out_path)
    src_file = Path(existing_path) if existing_path is not None else out_file
    merged_sources: dict[str, dict[str, Any]] = {}
    preserved_meta: dict[str, Any] = {}

    if merge_existing and src_file.is_file():
        prev = json.loads(src_file.read_text())
        if isinstance(prev, dict):
            for k, v in prev.items():
                if k not in ("episode_indices", "excluded_episode_indices", "excluded", "total_excluded", "sources"):
                    preserved_meta[k] = v
        if isinstance(prev, dict) and isinstance(prev.get("sources"), dict):
            for sname, sentry in prev["sources"].items():
                merged_sources[str(sname)] = _normalize_source_entry(str(sname), sentry)
            # Preserve any top-level indices not accounted for by named sources without clobbering existing["existing"].
            covered = {i for s in merged_sources.values() for i in s["episode_indices"]}
            prev_top = load_excluded_indices(src_file)
            orphan = sorted(prev_top - covered)
            if orphan:
                prev_existing = merged_sources.get("existing")
                if prev_existing is not None:
                    combined = sorted(set(prev_existing["episode_indices"]) | set(orphan))
                    merged_sources["existing"] = {**prev_existing, "count": len(combined), "episode_indices": combined}
                else:
                    merged_sources["existing"] = {"count": len(orphan), "episode_indices": orphan}
        else:
            prev_idxs = sorted(load_excluded_indices(src_file))
            if prev_idxs:
                merged_sources["existing"] = {"count": len(prev_idxs), "episode_indices": prev_idxs}

    for sname, sentry in sources.items():
        merged_sources[str(sname)] = _normalize_source_entry(str(sname), sentry)

    union_indices = sorted({i for s in merged_sources.values() for i in s["episode_indices"]})
    manifest: dict[str, Any] = {
        "episode_indices": union_indices,
        "total_excluded": len(union_indices),
        "sources": merged_sources,
    }
    for k, v in preserved_meta.items():
        manifest[k] = v
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in ("episode_indices", "total_excluded", "sources"):
                manifest[k] = v

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _nullable_float(value: str) -> float | None:
    low = value.strip().lower()
    if low in ("none", "off", "disable", "disabled", "null"):
        return None
    val = float(value)
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError(f"Expected finite float or 'none', got {value!r}")
    return val


def add_imaging_args(parser: argparse.ArgumentParser, *, allow_preset_alias: bool = False) -> None:
    """Register standard imaging quality threshold CLI flags on an ArgumentParser."""
    preset_flags = ("--imaging-preset", "--preset") if allow_preset_alias else ("--imaging-preset",)
    parser.add_argument(
        *preset_flags,
        dest="imaging_preset",
        choices=tuple(sorted(PRESETS)),
        default=DEFAULT_PRESET,
        help=f"calibrated imaging threshold preset: 'standard' or 'conservative' (default {DEFAULT_PRESET})",
    )
    parser.add_argument(
        "--imaging-cameras",
        type=str,
        default=None,
        help="comma-separated camera keys to inspect, or 'all' for all RGB cameras "
        "(default: cam_high/cam_head if present, else non-wrist RGB)",
    )
    parser.add_argument(
        "--imaging-camera-mode",
        choices=("any", "all"),
        default=DEFAULT_CAMERA_MODE,
        help=f"flag episode if 'any' or 'all' checked cameras fail (default {DEFAULT_CAMERA_MODE})",
    )
    parser.add_argument(
        "--imaging-frames-per-episode",
        type=int,
        default=DEFAULT_FRAMES_PER_EPISODE,
        help=f"uniformly sampled frames per episode, 0 = all frames (default {DEFAULT_FRAMES_PER_EPISODE})",
    )
    parser.add_argument(
        "--no-wrist-safe",
        dest="wrist_safe",
        action="store_false",
        default=DEFAULT_WRIST_SAFE,
        help="also flag wrist cameras for underexposure/low_contrast (disabled by default to avoid drawer/cabinet FPs)",
    )
    parser.add_argument(
        "--max-white-clip",
        type=_nullable_float,
        default=_UNSET,
        help=f"override extreme RGB whiteout w250 >= threshold; 'none' disables whiteout checks "
        f"(preset default: standard={PRESETS['standard']['max_white_clip']}, "
        f"conservative={PRESETS['conservative']['max_white_clip']})",
    )
    parser.add_argument(
        "--max-luma-mean",
        type=_nullable_float,
        default=_UNSET,
        help="optional standalone mean-luma ceiling (0-255); 'none' disables (default disabled in calibrated presets)",
    )
    parser.add_argument(
        "--dimmed-min-p99",
        type=_nullable_float,
        default=_UNSET,
        help=f"dimmed-whiteout min luma p99 (preset default {DEFAULT_DIMMED_MIN_P99})",
    )
    parser.add_argument(
        "--dimmed-min-ceil-clip",
        type=_nullable_float,
        default=_UNSET,
        help=f"dimmed-whiteout min ceil_clip_6 fraction; 'none' disables dimmed_whiteout "
        f"(standard={PRESETS['standard']['dimmed_min_ceil_clip']}, "
        f"conservative={PRESETS['conservative']['dimmed_min_ceil_clip']})",
    )
    parser.add_argument(
        "--dimmed-max-luma-std",
        type=_nullable_float,
        default=_UNSET,
        help=f"dimmed-whiteout max luma std (standard={PRESETS['standard']['dimmed_max_luma_std']}, "
        f"conservative={PRESETS['conservative']['dimmed_max_luma_std']})",
    )
    parser.add_argument(
        "--dimmed-max-sobel",
        type=_nullable_float,
        default=_UNSET,
        help=f"dimmed-whiteout max Sobel mean (standard={PRESETS['standard']['dimmed_max_sobel']}, "
        f"conservative={PRESETS['conservative']['dimmed_max_sobel']})",
    )
    parser.add_argument(
        "--max-black-clip",
        type=_nullable_float,
        default=_UNSET,
        help=f"flag underexposed if fraction of pixels <= {int(BLACK_LUMA)} reaches this; 'none' disables "
        f"(standard={PRESETS['standard']['max_black_clip']}, conservative={PRESETS['conservative']['max_black_clip']})",
    )
    parser.add_argument(
        "--min-luma-mean",
        type=_nullable_float,
        default=_UNSET,
        help=f"flag underexposed if frame mean luma <= this (0-255); 'none' disables "
        f"(standard={PRESETS['standard']['min_luma_mean']}, conservative={PRESETS['conservative']['min_luma_mean']})",
    )
    parser.add_argument(
        "--min-dynamic-range",
        type=_nullable_float,
        default=_UNSET,
        help=f"flag low_contrast if p95-p5 luma span < this; 'none' disables "
        f"(standard={PRESETS['standard']['min_dynamic_range']}, "
        f"conservative={PRESETS['conservative']['min_dynamic_range']})",
    )
    parser.add_argument(
        "--min-luma-std",
        type=_nullable_float,
        default=_UNSET,
        help=f"flag low_contrast if luma std < this; 'none' disables "
        f"(standard={PRESETS['standard']['min_luma_std']}, conservative={PRESETS['conservative']['min_luma_std']})",
    )
    parser.add_argument(
        "--min-sharpness",
        type=_nullable_float,
        default=_UNSET,
        help=f"flag blurry if noise-subtracted 2x2 Laplacian variance < this; 'none' disables "
        f"(standard={PRESETS['standard']['min_sharpness']}, conservative={PRESETS['conservative']['min_sharpness']})",
    )
    parser.add_argument(
        "--min-sharpness-norm",
        type=_nullable_float,
        default=_UNSET,
        help="optional floor on contrast-normalized sharpness (default disabled / 'none')",
    )
    parser.add_argument(
        "--min-bad-frame-ratio",
        type=float,
        default=DEFAULT_MIN_BAD_FRAME_RATIO,
        help=(
            f"min fraction of sampled frames failing a criterion to flag a camera "
            f"(default {DEFAULT_MIN_BAD_FRAME_RATIO})"
        ),
    )


def imaging_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Extract keyword arguments for `check_hdf5_episode` / `scan_*` from parsed CLI args."""
    out: dict[str, Any] = {
        "preset": getattr(args, "imaging_preset", DEFAULT_PRESET),
        "cameras": args.imaging_cameras,
        "frames_per_episode": args.imaging_frames_per_episode,
        "camera_mode": args.imaging_camera_mode,
        "min_bad_frame_ratio": args.min_bad_frame_ratio,
        "wrist_safe": getattr(args, "wrist_safe", DEFAULT_WRIST_SAFE),
    }
    for key in (
        "max_white_clip",
        "max_luma_mean",
        "dimmed_min_p99",
        "dimmed_min_ceil_clip",
        "dimmed_max_luma_std",
        "dimmed_max_sobel",
        "max_black_clip",
        "min_luma_mean",
        "min_dynamic_range",
        "min_luma_std",
        "min_sharpness",
        "min_sharpness_norm",
    ):
        val = getattr(args, key, _UNSET)
        if val is not _UNSET:
            out[key] = val
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--lerobot", type=Path, help="LeRobot v3 dataset folder")
    src.add_argument(
        "--raw",
        type=Path,
        action="append",
        help="raw HDF5 run or seed folder (repeatable; scans seed*/episode_*.hdf5 or episode_*.hdf5)",
    )
    parser.add_argument("--out", type=Path, help="write full imaging quality exclusion report JSON here")
    parser.add_argument(
        "--excluded-manifest",
        type=Path,
        default=None,
        help="write/merge an OpenWAM-compatible excluded_episodes.json ({'episode_indices': [...], 'sources': ...})",
    )
    parser.add_argument(
        "--merge-exclude",
        type=Path,
        action="append",
        default=None,
        help="additional exclusion JSON file(s) to merge into --excluded-manifest (repeatable)",
    )
    parser.add_argument(
        "--parquet-prefilter",
        action="store_true",
        help="for --lerobot, pre-filter episodes via meta/episodes parquet image stats (~3.3x faster exposure scan)",
    )
    parser.add_argument(
        "--export-samples",
        type=Path,
        default=None,
        help="export worst-flagged, borderline-flagged, and borderline-clean sample PNGs + index.html here",
    )
    parser.add_argument(
        "--samples-per-bucket",
        type=int,
        default=6,
        help="max sample frames per (category, bucket) when --export-samples is set (default 6)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="parallel workers across video or HDF5 files (default 4)",
    )
    parser.add_argument(
        "--video-backend",
        choices=("auto", "av", "cv2", "ffmpeg"),
        default="auto",
        help="video decoding backend for --lerobot (default auto: av -> cv2 -> ffmpeg)",
    )
    parser.add_argument(
        "--all-episodes",
        action="store_true",
        help="for --raw, scan rejected episodes in addition to accepted=true episodes",
    )
    parser.add_argument("--top-k", type=int, default=20, help="number of worst offenders in summary (default 20)")
    add_imaging_args(parser, allow_preset_alias=True)
    args = parser.parse_args()
    if args.merge_exclude and args.excluded_manifest is None:
        parser.error("--merge-exclude requires --excluded-manifest")

    kwargs = imaging_kwargs_from_args(args)
    if args.lerobot is not None:
        result = scan_lerobot(
            args.lerobot,
            parquet_prefilter=args.parquet_prefilter,
            workers=args.workers,
            top_k=args.top_k,
            video_backend=args.video_backend,
            export_samples=args.export_samples,
            samples_per_bucket=args.samples_per_bucket,
            **kwargs,
        )
    else:
        result = scan_raw(
            args.raw,
            accepted_only=not args.all_episodes,
            workers=args.workers,
            top_k=args.top_k,
            export_samples=args.export_samples,
            samples_per_bucket=args.samples_per_bucket,
            **kwargs,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")

    if args.excluded_manifest is not None:
        sources: dict[str, Any] = {
            "imaging_quality": {
                "episode_indices": result["excluded_episode_indices"],
                "preset": result["thresholds"].get("preset", DEFAULT_PRESET),
                "by_reason": result["by_reason"],
            }
        }
        for idx, extra_path in enumerate(args.merge_exclude or ()):
            key = extra_path.stem or f"extra_{idx}"
            if key in sources:
                key = f"{key}_{idx}"
            sources[key] = extra_path
        manifest = write_excluded_episodes_manifest(
            args.excluded_manifest,
            sources,
            extra_meta={"dataset": result["dataset"], "episodes": result["episodes"]},
        )
        result["excluded_manifest"] = str(args.excluded_manifest)
        result["excluded_manifest_total"] = manifest["total_excluded"]

    summary = {
        k: v
        for k, v in result.items()
        if k not in ("flagged", "excluded_episode_indices", "excluded_episode_paths", "per_camera_distributions")
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
