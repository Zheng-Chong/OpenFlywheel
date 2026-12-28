"""Human-like reach-to-grasp motion primitives for scripted dexterous-hand experts (pure numpy, CPU-testable).

The legacy experts drive hover -> pre-grasp -> grip as three separate smoothstep segments: the wrist stops at
every waypoint, the hand snaps to its preshape at the start and then freezes, the thumb closes completely
before the fingers start, and the object is raised by the lift column alone. This module replaces those
pieces with motion closer to human reach-to-grasp (Jeannerod's transport / grip coupling):

- `ReachPath`: the same hover / pre-grasp / grip polyline with rounded corners, traversed in one movement
  (no stop at waypoints); the last part of the pre-grasp -> grip slide stays a straight line along the
  approach direction, and the corners cut stay inside the region between the original segments.
- `reach_time_law`: one minimum-jerk profile over the whole path, warped so the speed peaks before half
  time (a longer deceleration phase, as in human precision reaches); `reach_steps` scales duration with
  path length (Fitts-like).
- `aperture_profile`: joints that close during the grasp open toward a maximum grip aperture early in the
  transport and close back to the verified preshape exactly when the slide starts; joints that do not move
  during closure (tucked fingers) go straight to the preshape in the first half.
- `closure_profile`: thumb leads the fingers by a fraction of the closure instead of finishing first.
- `lift_offset`: object leaves the support vertically, with a small pull toward the body later in the lift.
- `sample_style`: per-episode variation (duration, speed-peak timing, aperture, corner radius, thumb lead,
  lift split), deterministic in the object's start pose so a layout always replays the same motion.

`motion_profile()` reads `OFW_DEXHAND_MOTION` (`humanlike` default, `legacy` restores the old motion for
same-layout A/B comparison); `run_batch.py --motion-profile` sets it for the workers and pins it in
`collection_config.json` so `--resume` keeps it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import os

import numpy as np

MOTION_ENV = "OFW_DEXHAND_MOTION"
PROFILES = ("humanlike", "legacy")


def resolve_profile(value: str | None) -> str:
    """Validate a motion profile name; empty means the default `humanlike`."""
    name = (value or "").strip().lower() or PROFILES[0]
    if name not in PROFILES:
        raise ValueError(f"{MOTION_ENV} / --motion-profile must be one of {PROFILES}, got {value!r}")
    return name


def motion_profile() -> str:
    """Return the active motion profile from `OFW_DEXHAND_MOTION` (`humanlike` when unset)."""
    return resolve_profile(os.environ.get(MOTION_ENV))


def minimum_jerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def window(t: float, start: float, end: float) -> float:
    """Minimum-jerk progress of a sub-movement that runs over normalized time `[start, end]`."""
    if end <= start:
        return 1.0 if t >= end else 0.0
    return minimum_jerk((float(t) - start) / (end - start))


@dataclass(frozen=True)
class MotionStyle:
    duration_scale: float = 1.0
    peak_frac: float = 0.42  # normalized time of peak wrist speed (< 0.5: longer deceleration)
    mga_gain: float = 0.35  # fraction of the way from preshape toward open at maximum grip aperture
    mga_time: float = 0.62  # normalized time (of the transport before the slide) of maximum aperture
    hover_radius: float = 0.055  # m corner rounding at the hover waypoint
    thumb_lead: float = 0.35  # fraction of closure time the thumb starts before the fingers
    lift_column_share: float = 0.5  # share of the lift height done by the lift column (arm does the rest)
    lift_retract: float = 0.012  # m pull toward the body during the second half of the lift

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def episode_seed(*arrays: np.ndarray | float) -> int:
    """Stable 32-bit seed from rounded start-state values (same layout -> same seed)."""
    flat = np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays]) if arrays else np.zeros(1)
    key = np.round(flat, 4).tobytes()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def sample_style(seed: int) -> MotionStyle:
    rng = np.random.default_rng(int(seed))
    return MotionStyle(
        duration_scale=float(rng.uniform(0.90, 1.12)),
        peak_frac=float(rng.uniform(0.38, 0.46)),
        mga_gain=float(rng.uniform(0.25, 0.45)),
        mga_time=float(rng.uniform(0.55, 0.70)),
        hover_radius=float(rng.uniform(0.04, 0.07)),
        thumb_lead=float(rng.uniform(0.25, 0.40)),
        lift_column_share=float(rng.uniform(0.40, 0.60)),
        lift_retract=float(rng.uniform(0.008, 0.020)),
    )


def reach_time_law(n: int, peak_frac: float = 0.42) -> np.ndarray:
    """Path progress `s_i` (i = 1..n, `s_n = 1`) of a minimum-jerk profile whose speed peaks near `peak_frac`."""
    n = max(1, int(n))
    gamma = math.log(0.5) / math.log(float(np.clip(peak_frac, 0.30, 0.50)))
    return np.array([minimum_jerk((i / n) ** gamma) for i in range(1, n + 1)], dtype=np.float64)


def reach_steps(path_length: float, style: MotionStyle | None = None, lo: int = 70, hi: int = 120) -> int:
    """Fitts-like duration (30 Hz steps): logarithmic in path length, scaled by the episode style."""
    scale = style.duration_scale if style is not None else 1.0
    base = 36.0 + 22.0 * math.log2(1.0 + max(0.0, float(path_length)) / 0.04)
    return int(round(scale * float(np.clip(base, lo, hi))))


class ReachPath:
    """Arc-length parameterized polyline through `points` with each interior corner rounded by a quadratic Bezier.

    `radii[k]` is the requested rounding radius at interior point `k + 1`; it is capped at `cap` times each
    adjacent segment length so the straight tail of the last segment survives. `slide_start` is the path
    fraction where the final straight segment begins (after the last rounded corner).
    """

    def __init__(self, points: list[np.ndarray], radii: list[float], cap: float = 0.4, samples: int = 24) -> None:
        pts = [np.asarray(points[0], dtype=np.float64).reshape(3)]
        for p in points[1:]:
            p = np.asarray(p, dtype=np.float64).reshape(3)
            if float(np.linalg.norm(p - pts[-1])) > 1e-6:
                pts.append(p)
        if len(pts) == 1:
            pts.append(pts[0].copy())
        radii = list(radii) + [0.0] * max(0, len(pts) - 2 - len(radii))

        out = [pts[0]]
        last_corner_end = 0
        for k in range(1, len(pts) - 1):
            a, c, b = pts[k - 1], pts[k], pts[k + 1]
            l_in, l_out = float(np.linalg.norm(c - a)), float(np.linalg.norm(b - c))
            r = min(float(radii[k - 1]), cap * l_in, cap * l_out)
            if r <= 1e-4:
                out.append(c)
                last_corner_end = len(out) - 1
                continue
            d_in, d_out = (c - a) / l_in, (b - c) / l_out
            p_a, p_b = c - r * d_in, c + r * d_out
            out.append(p_a)
            for j in range(1, samples):
                u = j / samples
                out.append((1 - u) ** 2 * p_a + 2 * u * (1 - u) * c + u * u * p_b)
            out.append(p_b)
            last_corner_end = len(out) - 1
        out.append(pts[-1])

        self.points = np.asarray(out, dtype=np.float64)
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.cum = np.r_[0.0, np.cumsum(seg)]
        self.length = float(self.cum[-1])
        self.slide_start = float(self.cum[last_corner_end] / self.length) if self.length > 1e-9 else 1.0

    def point(self, s: float) -> np.ndarray:
        if self.length <= 1e-9:
            return self.points[-1].copy()
        d = float(np.clip(s, 0.0, 1.0)) * self.length
        i = int(np.clip(np.searchsorted(self.cum, d, side="right") - 1, 0, len(self.points) - 2))
        span = self.cum[i + 1] - self.cum[i]
        u = 0.0 if span <= 1e-12 else (d - self.cum[i]) / span
        return self.points[i] + u * (self.points[i + 1] - self.points[i])


def grasp_reach_path(
    start: np.ndarray,
    hover: np.ndarray,
    pre: np.ndarray,
    grip: np.ndarray,
    style: MotionStyle | None = None,
    pre_radius: float = 0.02,
) -> ReachPath:
    """Rounded start -> hover -> pre-grasp -> grip path; the corner at the pre-grasp point is kept small."""
    hover_r = style.hover_radius if style is not None else MotionStyle().hover_radius
    return ReachPath([start, hover, pre, grip], [hover_r, pre_radius], cap=0.35)


def aperture_profile(
    h0: np.ndarray,
    q_pre: np.ndarray,
    q_target: np.ndarray,
    q_open: np.ndarray,
    style: MotionStyle | None = None,
    active_tol: float = 1e-3,
):
    """Return `f(tau) -> hand q` for normalized transport time `tau` in [0, 1] (1 = slide start, hand at preshape).

    Active joints (those that move between preshape and grasp target) go `h0 -> q_mga -> q_pre`, with
    `q_mga = q_pre + mga_gain * (q_open - q_pre)` reached at `mga_time`; passive joints go `h0 -> q_pre` by 0.5.
    """
    style = style or MotionStyle()
    h0 = np.asarray(h0, dtype=np.float64)
    q_pre = np.asarray(q_pre, dtype=np.float64)
    active = np.abs(np.asarray(q_target, dtype=np.float64) - q_pre) > active_tol
    q_mga = np.where(active, q_pre + style.mga_gain * (np.asarray(q_open, dtype=np.float64) - q_pre), q_pre)
    t_m = float(np.clip(style.mga_time, 0.2, 0.9))

    def f(tau: float) -> np.ndarray:
        tau = float(np.clip(tau, 0.0, 1.0))
        if tau <= t_m:
            act = h0 + (q_mga - h0) * window(tau, 0.0, t_m)
        else:
            act = q_mga + (q_pre - q_mga) * window(tau, t_m, 1.0)
        pas = h0 + (q_pre - h0) * window(tau, 0.0, 0.5)
        return np.where(active, act, pas)

    return f


def closure_profile(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    thumb_joints: int,
    n: int,
    thumb_lead: float = 0.35,
) -> list[np.ndarray]:
    """Hand commands from `q_start` to `q_goal` in `n` steps; the first `thumb_joints` joints lead the rest."""
    q_start = np.asarray(q_start, dtype=np.float64)
    q_goal = np.asarray(q_goal, dtype=np.float64)
    n = max(1, int(n))
    k = int(np.clip(thumb_joints, 0, q_start.size))
    lead = float(np.clip(thumb_lead, 0.0, 0.6)) if k > 0 else 0.0
    thumb_end = max(lead + 0.3, 0.6) if k > 0 else 1.0
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = np.full(q_start.size, window(t, lead, 1.0))
        u[:k] = window(t, 0.0, thumb_end)
        out.append(q_start + (q_goal - q_start) * u)
    return out


def lift_offset(t: float, lift_delta: float, toward_body_xy: np.ndarray, retract: float) -> np.ndarray:
    """World offset of the hand at normalized lift time `t`: vertical first, pull toward the body after 30 %."""
    up = float(lift_delta) * minimum_jerk(t)
    back = float(retract) * window(t, 0.3, 1.0)
    d = np.asarray(toward_body_xy, dtype=np.float64).reshape(2)
    return np.array([back * d[0], back * d[1], up], dtype=np.float64)


__all__ = [
    "MOTION_ENV",
    "PROFILES",
    "MotionStyle",
    "ReachPath",
    "aperture_profile",
    "closure_profile",
    "episode_seed",
    "grasp_reach_path",
    "lift_offset",
    "minimum_jerk",
    "motion_profile",
    "reach_steps",
    "reach_time_law",
    "sample_style",
    "window",
]
