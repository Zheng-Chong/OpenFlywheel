"""Unified pure-CPU tactile and contact observation bridge across dexterous hands.

Integrates:
1. ``RobotManager.get_tactile_contact()`` (``robodojo.native_normal_contact.v1``),
2. ``scripts/dexhands/tacmap_adapter.py`` (``metric_depth()`` kept strictly in metres),
3. ``env/robot_manager/wuji_tactile_contract.py`` (``decode()`` preserving ``"normalized"`` vs ``"N"``),
4. Calibrated commanded-vs-measured joint-position lag detection (``JointLagCalibrator``).

Pure-CPU at import and runtime (zero ``isaacsim``, ``omni``, ``pxr``, or ``mujoco`` imports).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from env.robot_manager.wuji_tactile_contract import decode as decode_wuji_packet
from scripts.dexhands.dexagent_tools import (
    FINGERS,
    HAND_PAIR_FRICTION,
    OPPOSITION_MIN_DEG,
    finger_of_joint,
    grasp_opposition_test,
    joint_role,
)
from scripts.dexhands.hand_registry import DexHandSpec, get_dexhand_spec


def _normalize_T(T: np.ndarray | Sequence[float] | None) -> np.ndarray:
    if T is None:
        return np.eye(4, dtype=np.float64)
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape == (7,):
        # [px, py, pz, qw, qx, qy, qz]
        M = np.eye(4, dtype=np.float64)
        if np.all(np.isfinite(arr[:3])):
            M[:3, 3] = arr[:3]
        q_wxyz = arr[3:]
        if np.all(np.isfinite(q_wxyz)):
            q_norm = float(np.linalg.norm(q_wxyz))
            if q_norm > 1e-12:
                q_unit = q_wxyz / q_norm
                M[:3, :3] = Rotation.from_quat([q_unit[1], q_unit[2], q_unit[3], q_unit[0]]).as_matrix()
        return M
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform or 7-vec wxyz pose, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        M = np.eye(4, dtype=np.float64)
        if np.all(np.isfinite(arr[:3, 3])):
            M[:3, 3] = arr[:3, 3]
        if np.all(np.isfinite(arr[:3, :3])):
            M[:3, :3] = arr[:3, :3]
        return M
    return arr


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    return np.asarray(val, dtype=np.float64)


def _unit_vec(v: Sequence[float] | np.ndarray, default: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n > 1e-12:
        return arr / n
    return np.asarray(default, dtype=np.float64)


def _infer_finger_from_link(link_name: str, spec: DexHandSpec, side: str) -> str:
    found = spec.finger_for_link(link_name, side=side)
    if found is not None:
        return found
    low = link_name.lower()
    for f in FINGERS:
        if f in low:
            return f
    if "little" in low:
        return "pinky"
    return "palm"


@dataclass(frozen=True)
class ContactObservation:
    """Normalized per-link tactile or contact observation preserving physical units."""

    finger: str
    link_name: str
    side: str
    source: str
    unit: str
    normal_force_N: float | None = None
    metric_depth_m: float | None = None
    normalized_load: float | None = None
    joint_lag_rad: float | None = None
    position_w: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    normal_w: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    in_contact: bool = True
    confidence: float = 1.0
    calibration_status: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.unit not in ("N", "m", "normalized", "rad"):
            raise ValueError(f"Unsupported contact unit: {self.unit!r}")
        if self.unit != "N" and self.normal_force_N is not None:
            raise ValueError(
                f"Unit mismatch: normal_force_N must remain None when unit={self.unit!r} (never conflate units with N)"
            )
        for attr_name in ("normal_force_N", "metric_depth_m", "normalized_load", "joint_lag_rad", "confidence"):
            val = getattr(self, attr_name)
            if val is not None and not np.isfinite(float(val)):
                raise ValueError(f"{attr_name} must be finite, got {val!r}")
        pos_arr = np.asarray(self.position_w, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos_arr)):
            raise ValueError(f"position_w must be finite, got {pos_arr.tolist()}")
        n_arr = np.asarray(self.normal_w, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(n_arr)):
            raise ValueError(f"normal_w must be finite, got {n_arr.tolist()}")
        object.__setattr__(self, "position_w", pos_arr)
        object.__setattr__(self, "normal_w", _unit_vec(n_arr))

    def effective_force_N(self, force_fallback_N: float = 1.0) -> float:
        """Return calibrated Newton force when ``unit=='N'``, or explicit fallback for non-Newton geometry."""
        if self.unit == "N" and self.normal_force_N is not None:
            return float(self.normal_force_N)
        return float(force_fallback_N)

    def to_dexagent_contact(
        self,
        mu: float = HAND_PAIR_FRICTION[0],
        mu_torsion: float = HAND_PAIR_FRICTION[1],
        *,
        force_fallback_N: float = 1.0,
    ) -> dict[str, Any]:
        """Serialize to DexAgent contact dict compatible with ``q1_metric`` & ``grasp_opposition_test``."""
        return {
            "link": self.finger,
            "geom": self.link_name,
            "pos": self.position_w.copy(),
            "point": self.position_w.copy(),
            "normal": self.normal_w.copy(),
            "force": self.effective_force_N(force_fallback_N=force_fallback_N),
            "mu": float(mu),
            "mu_torsion": float(mu_torsion),
            "unit": self.unit,
            "source": self.source,
        }


@dataclass(frozen=True)
class UnifiedTactileSnapshot:
    """Multi-source fused snapshot across a dexterous hand at one instant."""

    hand_name: str
    side: str
    observations: tuple[ContactObservation, ...]
    active_fingers: tuple[str, ...]
    total_normal_force_N: float | None
    max_metric_depth_m: float | None
    joint_lag_by_finger: dict[str, float]
    sources_present: tuple[str, ...]

    def to_dexagent_contacts(
        self,
        mu: float = HAND_PAIR_FRICTION[0],
        mu_torsion: float = HAND_PAIR_FRICTION[1],
        *,
        active_only: bool = True,
        force_fallback_N: float = 1.0,
    ) -> list[dict[str, Any]]:
        obs = [o for o in self.observations if (not active_only or o.in_contact)]
        return [o.to_dexagent_contact(mu=mu, mu_torsion=mu_torsion, force_fallback_N=force_fallback_N) for o in obs]

    def opposing_contact(
        self,
        com: Sequence[float] | np.ndarray | None = None,
        *,
        min_opposition_deg: float = OPPOSITION_MIN_DEG,
        require_thumb: bool = False,
        min_force_N: float = 0.05,
        max_press_frac: float = 0.85,
    ) -> dict[str, Any]:
        """Evaluate whether active observations span opposing sides of the grasped object."""
        active = [o for o in self.observations if o.in_contact]
        fingers = tuple(sorted({o.finger for o in active}))
        if len(fingers) < 2:
            return {
                "ok": False,
                "pair": None,
                "opposition_deg": 0.0,
                "active_fingers": list(fingers),
                "reason": "fewer than two active contact fingers",
            }
        if require_thumb and "thumb" not in fingers:
            return {
                "ok": False,
                "pair": None,
                "opposition_deg": 0.0,
                "active_fingers": list(fingers),
                "reason": "thumb contact missing",
            }

        newton_fingers = {o.finger for o in active if o.unit == "N" and o.normal_force_N is not None}
        prioritized = [
            o for o in active if (o.finger not in newton_fingers) or (o.unit == "N" and o.normal_force_N is not None)
        ]

        if com is not None:
            contacts = [o.to_dexagent_contact() for o in prioritized]
            res = grasp_opposition_test(
                contacts,
                com,
                min_opposition_deg=min_opposition_deg,
                min_force_N=min_force_N,
                max_press_frac=max_press_frac,
                seated=False,
            )
            best = res.get("best_pair")
            return {
                "ok": bool(res["ok"]),
                "pair": best["pair"] if best else None,
                "opposition_deg": float(res["opposition_deg"]),
                "active_fingers": list(fingers),
                "reason": "; ".join(res["issues"]) if res["issues"] else "ok",
            }

        # Geometry-free fallback when object COM is unavailable: compare per-finger mean normals
        by_finger: dict[str, np.ndarray] = {}
        for o in prioritized:
            w = o.effective_force_N(force_fallback_N=1.0)
            by_finger[o.finger] = by_finger.get(o.finger, np.zeros(3, dtype=np.float64)) + o.normal_w * w

        names = sorted(by_finger)
        best_pair: list[str] | None = None
        best_deg = 0.0
        for i in range(len(names)):
            ni = _unit_vec(by_finger[names[i]])
            for j in range(i + 1, len(names)):
                nj = _unit_vec(by_finger[names[j]])
                deg = float(np.degrees(np.arccos(np.clip(float(ni @ nj), -1.0, 1.0))))
                if deg > best_deg:
                    best_deg = deg
                    best_pair = [names[i], names[j]]
        ok = best_deg >= float(min_opposition_deg)
        return {
            "ok": ok,
            "pair": best_pair,
            "opposition_deg": round(best_deg, 1),
            "active_fingers": list(fingers),
            "reason": "ok" if ok else f"max opposition {best_deg:.1f} deg < {min_opposition_deg:g} deg",
        }


class JointLagCalibrator:
    """Baseline-calibrated commanded-vs-measured joint tracking lag detector."""

    def __init__(self, default_threshold_rad: float = 0.04) -> None:
        self.default_threshold_rad: float = float(default_threshold_rad)
        self.baseline_mean_rad: dict[str, float] = {}
        self.baseline_std_rad: dict[str, float] = {}
        self.finger_thresholds_rad: dict[str, float] = {f: float(default_threshold_rad) for f in FINGERS}

    def fit_baseline(
        self,
        cmd_seq: np.ndarray | Sequence[Sequence[float]],
        meas_seq: np.ndarray | Sequence[Sequence[float]],
        joint_names: Sequence[str],
        *,
        sigma_mult: float = 3.0,
        min_threshold_rad: float = 0.04,
    ) -> dict[str, float]:
        """Learn free-air joint tracking lag statistics so unloaded servo lag does not trigger contact."""
        q_cmd = np.asarray(cmd_seq, dtype=np.float64)
        q_meas = np.asarray(meas_seq, dtype=np.float64)
        if q_cmd.shape != q_meas.shape or q_cmd.ndim != 2 or q_cmd.shape[1] != len(joint_names):
            raise ValueError("cmd_seq and meas_seq must be [T, D] arrays matching joint_names")

        err = np.abs(q_cmd - q_meas)
        per_finger_errs: dict[str, list[np.ndarray]] = {f: [] for f in FINGERS}
        for idx, jn in enumerate(joint_names):
            fin = finger_of_joint(jn)
            if fin is not None and joint_role(jn) in ("flex", "pinky_arch"):
                per_finger_errs[fin].append(err[:, idx])

        for fin, cols in per_finger_errs.items():
            if not cols:
                self.baseline_mean_rad[fin] = 0.0
                self.baseline_std_rad[fin] = 0.0
                self.finger_thresholds_rad[fin] = float(min_threshold_rad)
                continue
            stack = np.stack(cols, axis=1)
            per_step_max = np.max(stack, axis=1)
            mu = float(np.mean(per_step_max))
            sd = float(np.std(per_step_max))
            self.baseline_mean_rad[fin] = mu
            self.baseline_std_rad[fin] = sd
            self.finger_thresholds_rad[fin] = max(float(min_threshold_rad), mu + float(sigma_mult) * sd + 0.01)

        return dict(self.finger_thresholds_rad)

    def measure_lag(
        self,
        q_cmd: Sequence[float] | np.ndarray,
        q_meas: Sequence[float] | np.ndarray,
        joint_names: Sequence[str],
    ) -> dict[str, dict[str, float | bool]]:
        """Evaluate per-finger tracking lag against learned free-air thresholds."""
        cmd = np.asarray(q_cmd, dtype=np.float64).ravel()
        meas = np.asarray(q_meas, dtype=np.float64).ravel()
        if len(cmd) != len(joint_names) or len(meas) != len(joint_names):
            raise ValueError("q_cmd, q_meas, and joint_names must have equal length")

        grouped: dict[str, list[float]] = {}
        for idx, jn in enumerate(joint_names):
            fin = finger_of_joint(jn)
            if fin is None or joint_role(jn) not in ("flex", "pinky_arch"):
                continue
            diff = float(cmd[idx] - meas[idx])
            if not np.isfinite(diff):
                continue
            grouped.setdefault(fin, []).append(diff)

        out: dict[str, dict[str, float | bool]] = {}
        for fin in FINGERS:
            diffs = grouped.get(fin, [])
            if not diffs:
                continue
            max_abs = float(max(abs(v) for v in diffs))
            mean_signed = float(np.mean(diffs))
            thresh = float(self.finger_thresholds_rad.get(fin, self.default_threshold_rad))
            excess = max(0.0, max_abs - thresh)
            out[fin] = {
                "max_abs_err_rad": max_abs,
                "mean_signed_lag_rad": mean_signed,
                "threshold_rad": thresh,
                "excess_rad": excess,
                "in_contact": bool(max_abs > thresh),
            }
        return out


class TactileContactBridge:
    """Unified CPU bridge across native contact, TacMap depth, Wuji tactile, and joint lag."""

    def __init__(
        self,
        spec_or_name: str | DexHandSpec = "sharpa_wave",
        *,
        side: str = "left",
        calibrator: JointLagCalibrator | None = None,
        native_force_threshold_N: float = 0.05,
        tacmap_depth_threshold_m: float = 0.0002,
        wuji_norm_threshold: float = 0.05,
        wuji_force_threshold_N: float = 0.05,
    ) -> None:
        self.spec: DexHandSpec = (
            spec_or_name if isinstance(spec_or_name, DexHandSpec) else get_dexhand_spec(spec_or_name)
        )
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.side: str = side
        self.calibrator: JointLagCalibrator = calibrator or JointLagCalibrator()
        self.native_force_threshold_N: float = float(native_force_threshold_N)
        self.tacmap_depth_threshold_m: float = float(tacmap_depth_threshold_m)
        self.wuji_norm_threshold: float = float(wuji_norm_threshold)
        self.wuji_force_threshold_N: float = float(wuji_force_threshold_N)

    def from_native_contact(
        self,
        payload: Mapping[Any, Any] | None,
        *,
        env_idx: int = 0,
        link_poses: Mapping[str, np.ndarray] | None = None,
    ) -> list[ContactObservation]:
        """Parse ``RobotManager.get_tactile_contact()`` payload (``robodojo.native_normal_contact.v1``)."""
        if not payload:
            return []
        env_data: Mapping[str, Any] | None
        if "schema" in payload:
            env_data = payload  # type: ignore[assignment]
        else:
            env_data = payload.get(env_idx)
        if not env_data:
            return []
        schema = env_data.get("schema")
        if schema and schema != "robodojo.native_normal_contact.v1":
            raise ValueError(f"Unexpected native contact schema: {schema!r}")

        links = [str(n) for n in env_data.get("link_names") or ()]
        forces_w = np.asarray(env_data.get("normal_force_world_N") or (), dtype=np.float64)
        poses_wxyz = env_data.get("link_pose_wxyz")
        poses_arr = np.asarray(poses_wxyz, dtype=np.float64) if poses_wxyz is not None else None
        out: list[ContactObservation] = []

        for idx, lk in enumerate(links):
            if idx >= len(forces_w):
                break
            fvec = np.asarray(forces_w[idx], dtype=np.float64)
            if not np.all(np.isfinite(fvec)):
                continue
            fmag = float(np.linalg.norm(fvec))
            if not np.isfinite(fmag):
                continue
            pos_w = np.zeros(3, dtype=np.float64)
            if link_poses and lk in link_poses:
                cand_pos = _normalize_T(link_poses[lk])[:3, 3]
                if np.all(np.isfinite(cand_pos)):
                    pos_w = cand_pos
            elif poses_arr is not None and idx < len(poses_arr):
                cand_pos = poses_arr[idx, :3].copy()
                if np.all(np.isfinite(cand_pos)):
                    pos_w = cand_pos

            # Reaction force on hand link points out of the object; inward normal into object is -fvec
            inward_n = _unit_vec(-fvec) if fmag > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            finger = _infer_finger_from_link(lk, self.spec, self.side)
            in_contact = fmag >= self.native_force_threshold_N
            out.append(
                ContactObservation(
                    finger=finger,
                    link_name=lk,
                    side=self.side,
                    source="native_contact",
                    unit="N",
                    normal_force_N=fmag,
                    position_w=pos_w,
                    normal_w=inward_n,
                    in_contact=in_contact,
                    confidence=1.0 if in_contact else 0.0,
                    calibration_status="sim_newton_aggregate",
                    meta={"schema": schema, "timestamp_s": env_data.get("timestamp_s")},
                )
            )
        return out

    def from_tacmap(
        self,
        sensor_or_depths: Any,
        *,
        env_idx: int = 0,
        link_poses: Mapping[str, np.ndarray] | None = None,
        finger_order: Sequence[str] = FINGERS,
    ) -> list[ContactObservation]:
        """Parse ``CompatibleTacmap.metric_depth()`` arrays strictly in metres (never Newtons)."""
        raw = sensor_or_depths.metric_depth() if hasattr(sensor_or_depths, "metric_depth") else sensor_or_depths
        link_map = self.spec.contact_link_map(self.side)
        out: list[ContactObservation] = []

        depth_by_finger: dict[str, np.ndarray] = {}
        if isinstance(raw, Mapping):
            for key, val in raw.items():
                arr = _to_numpy(val)
                if arr.ndim >= 3:
                    if env_idx < 0 or env_idx >= arr.shape[0]:
                        raise ValueError(f"env_idx={env_idx} out of bounds for batch size {arr.shape[0]}")
                    arr = arr[env_idx]
                fin = _infer_finger_from_link(str(key), self.spec, self.side) if key not in FINGERS else str(key)
                depth_by_finger[fin] = arr
        else:
            if not finger_order:
                raise ValueError("finger_order must be non-empty when parsing array TacMap depths")
            arr = _to_numpy(raw)
            if arr.ndim == 4:
                # [B, F, H, W]
                if env_idx < 0 or env_idx >= arr.shape[0]:
                    raise ValueError(f"env_idx={env_idx} out of bounds for batch size {arr.shape[0]}")
                arr = arr[env_idx]
            if arr.ndim == 3:
                for idx, fin in enumerate(finger_order):
                    if idx < arr.shape[0]:
                        depth_by_finger[fin] = arr[idx]
            elif arr.ndim == 2:
                depth_by_finger[finger_order[0]] = arr
            else:
                raise ValueError(f"Unsupported TacMap depth array shape: {arr.shape}")

        for fin, depth_m in depth_by_finger.items():
            finite = np.where(np.isfinite(depth_m), depth_m, 0.0)
            positive = np.maximum(finite, 0.0)
            max_d = float(np.max(positive)) if positive.size else 0.0
            active_mask = positive >= self.tacmap_depth_threshold_m
            active_frac = float(np.mean(active_mask)) if positive.size else 0.0
            lk = link_map.get(fin, f"{self.spec.side_prefixes[self.side]}{fin}")

            pos_w = np.zeros(3, dtype=np.float64)
            n_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            pose_val = None
            if link_poses:
                pose_val = link_poses.get(lk)
                if pose_val is None:
                    pose_val = link_poses.get(fin)
            if pose_val is not None:
                try:
                    T_lk = _normalize_T(pose_val)
                    if np.all(np.isfinite(T_lk[:3, 3])):
                        pos_w = T_lk[:3, 3].copy()
                    if np.all(np.isfinite(T_lk[:3, 2])):
                        n_w = _unit_vec(-T_lk[:3, 2])
                except ValueError:
                    pass

            in_contact = max_d >= self.tacmap_depth_threshold_m
            out.append(
                ContactObservation(
                    finger=fin,
                    link_name=lk,
                    side=self.side,
                    source="tacmap",
                    unit="m",
                    normal_force_N=None,
                    metric_depth_m=max_d,
                    position_w=pos_w,
                    normal_w=n_w,
                    in_contact=in_contact,
                    confidence=min(1.0, active_frac * 5.0) if in_contact else 0.0,
                    calibration_status="metric_depth_m",
                    meta={"active_taxel_fraction": active_frac, "mean_depth_m": float(np.mean(positive))},
                )
            )
        return out

    def from_wuji_packet(
        self,
        fmt: Mapping[str, Any],
        payload: bytes,
        *,
        finger: str = "thumb",
        link_name: str | None = None,
        link_pose_w: np.ndarray | Sequence[float] | None = None,
    ) -> ContactObservation:
        """Decode one Wuji hardware tactile packet via ``wuji_tactile_contract.decode()``."""
        decoded = decode_wuji_packet(fmt, payload)
        unit = str(decoded["point_unit"])
        link_map = self.spec.contact_link_map(self.side)
        lk = link_name or link_map.get(finger, f"{self.spec.side_prefixes[self.side]}{finger}")

        T_lk = _normalize_T(link_pose_w)
        pts = decoded["point_values"]
        mags = [float(np.linalg.norm([p["fx"], p["fy"], p["fz"]])) for p in pts]
        peak = max(mags, default=0.0)
        sum_mag = float(sum(mags))

        pos_w = T_lk[:3, 3].copy()
        if decoded["positions_link_m"] is not None and mags:
            weights = np.asarray(mags, dtype=np.float64)
            wsum = float(np.sum(weights))
            local_c = (
                np.sum(decoded["positions_link_m"] * weights[:, None], axis=0) / wsum
                if wsum > 1e-12
                else np.mean(decoded["positions_link_m"], axis=0)
            )
            pos_w = T_lk[:3, :3] @ local_c + T_lk[:3, 3]

        n_link = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if (
            decoded["aggregate_force_link_N"] is not None
            and float(np.linalg.norm(decoded["aggregate_force_link_N"])) > 1e-9
        ):
            n_link = _unit_vec(-np.asarray(decoded["aggregate_force_link_N"], dtype=np.float64))
        elif decoded["point_axes_to_link"] is not None and mags:
            axes = np.asarray(decoded["point_axes_to_link"], dtype=np.float64)
            n_link = _unit_vec(-np.mean(axes[:, :, 2], axis=0))
        n_w = _unit_vec(T_lk[:3, :3] @ n_link)

        if unit == "N":
            agg_vec = (
                decoded["aggregate_force_link_N"]
                if decoded["aggregate_force_link_N"] is not None
                else decoded["aggregate_N"]
            )
            agg_mag = float(np.linalg.norm(agg_vec))
            force_val = agg_mag if agg_mag > 0.0 else sum_mag
            in_contact = force_val >= self.wuji_force_threshold_N
            return ContactObservation(
                finger=finger,
                link_name=lk,
                side=self.side,
                source="wuji_tactile",
                unit="N",
                normal_force_N=force_val,
                position_w=pos_w,
                normal_w=n_w,
                in_contact=in_contact,
                confidence=1.0 if in_contact else 0.0,
                calibration_status=str(decoded["calibration_status"]),
                meta={"temperature_C": float(decoded["temperature_C"]), "n_taxels": len(pts)},
            )

        # Normalized taxels: preserve normalized unit and leave normal_force_N strictly None
        in_contact = peak >= self.wuji_norm_threshold
        return ContactObservation(
            finger=finger,
            link_name=lk,
            side=self.side,
            source="wuji_tactile",
            unit="normalized",
            normal_force_N=None,
            normalized_load=peak,
            position_w=pos_w,
            normal_w=n_w,
            in_contact=in_contact,
            confidence=min(1.0, peak) if in_contact else 0.0,
            calibration_status=str(decoded["calibration_status"]),
            meta={
                "temperature_C": float(decoded["temperature_C"]),
                "sum_normalized": sum_mag,
                "n_taxels": len(pts),
            },
        )

    def from_joint_lag(
        self,
        q_cmd: Sequence[float] | np.ndarray,
        q_meas: Sequence[float] | np.ndarray,
        joint_names: Sequence[str],
        *,
        link_poses: Mapping[str, np.ndarray] | None = None,
    ) -> list[ContactObservation]:
        """Infer resistive contact per finger using calibrated joint-position tracking lag."""
        lag_stats = self.calibrator.measure_lag(q_cmd, q_meas, joint_names)
        link_map = self.spec.contact_link_map(self.side)
        out: list[ContactObservation] = []

        for fin, info in lag_stats.items():
            max_err = float(info["max_abs_err_rad"])
            thresh = float(info["threshold_rad"])
            excess = float(info["excess_rad"])
            mean_signed = float(info.get("mean_signed_lag_rad", 0.0))
            if not (np.isfinite(max_err) and np.isfinite(thresh) and np.isfinite(excess) and np.isfinite(mean_signed)):
                continue
            lk = link_map.get(fin, f"{self.spec.side_prefixes[self.side]}{fin}")
            T_lk = np.eye(4, dtype=np.float64)
            if link_poses and lk in link_poses:
                try:
                    T_lk = _normalize_T(link_poses[lk])
                except ValueError:
                    T_lk = np.eye(4, dtype=np.float64)
            pos_w = T_lk[:3, 3].copy() if np.all(np.isfinite(T_lk[:3, 3])) else np.zeros(3, dtype=np.float64)
            n_w = _unit_vec(-T_lk[:3, 2]) if np.all(np.isfinite(T_lk[:3, 2])) else np.array([0.0, 0.0, 1.0])
            in_contact = bool(info["in_contact"])
            out.append(
                ContactObservation(
                    finger=fin,
                    link_name=lk,
                    side=self.side,
                    source="joint_lag",
                    unit="rad",
                    normal_force_N=None,
                    joint_lag_rad=max_err,
                    position_w=pos_w,
                    normal_w=n_w,
                    in_contact=in_contact,
                    confidence=min(1.0, excess / max(thresh, 1e-6)) if in_contact else 0.0,
                    calibration_status="calibrated_free_air_baseline",
                    meta=dict(info),
                )
            )
        return out

    def fuse(self, *obs_groups: Iterable[ContactObservation]) -> UnifiedTactileSnapshot:
        """Fuse observations from any combination of sources without conflating physical units."""
        all_obs: list[ContactObservation] = []
        for grp in obs_groups:
            all_obs.extend(grp)

        active = tuple(sorted({o.finger for o in all_obs if o.in_contact}))
        newton_obs = [o for o in all_obs if o.in_contact and o.unit == "N" and o.normal_force_N is not None]
        total_n = (
            float(sum(float(o.normal_force_N) for o in newton_obs if o.normal_force_N is not None))
            if any(o.unit == "N" for o in all_obs)
            else None
        )
        depth_vals = [float(o.metric_depth_m) for o in all_obs if o.metric_depth_m is not None]
        max_depth = float(max(depth_vals)) if depth_vals else None
        lag_map = {
            o.finger: float(o.joint_lag_rad) for o in all_obs if o.source == "joint_lag" and o.joint_lag_rad is not None
        }
        sources = tuple(sorted({o.source for o in all_obs}))

        return UnifiedTactileSnapshot(
            hand_name=self.spec.name,
            side=self.side,
            observations=tuple(all_obs),
            active_fingers=active,
            total_normal_force_N=total_n,
            max_metric_depth_m=max_depth,
            joint_lag_by_finger=lag_map,
            sources_present=sources,
        )

    def read_from_robot_manager(
        self,
        robot_manager: Any,
        robot: Any,
        *,
        env_idx: int = 0,
        tacmap: Any = None,
        wuji_packets: Sequence[tuple[str, Mapping[str, Any], bytes]]
        | Mapping[str, tuple[Mapping[str, Any], bytes]]
        | None = None,
        q_cmd: Sequence[float] | None = None,
        q_meas: Sequence[float] | None = None,
        joint_names: Sequence[str] | None = None,
    ) -> UnifiedTactileSnapshot:
        """Collect available tactile modalities from a RobotManager-compatible object into one snapshot."""
        get_tactile = getattr(robot_manager, "get_tactile_contact", None)
        native_payload = get_tactile(robot, env_idx_list=[env_idx]) if callable(get_tactile) else None
        link_poses: dict[str, np.ndarray] = {}
        if isinstance(native_payload, Mapping):
            env_rec = native_payload if "schema" in native_payload else native_payload.get(env_idx)
            if isinstance(env_rec, Mapping):
                for lk, pw in zip(env_rec.get("link_names") or (), env_rec.get("link_pose_wxyz") or ()):
                    try:
                        link_poses[str(lk)] = _normalize_T(pw)
                    except ValueError:
                        continue

        groups: list[list[ContactObservation]] = [
            self.from_native_contact(native_payload, env_idx=env_idx, link_poses=link_poses)
        ]

        if tacmap is not None:
            groups.append(self.from_tacmap(tacmap, env_idx=env_idx, link_poses=link_poses))

        if wuji_packets:
            wuji_obs: list[ContactObservation] = []
            items = (
                [(f, p[0], p[1]) for f, p in wuji_packets.items()]
                if isinstance(wuji_packets, Mapping)
                else list(wuji_packets)
            )
            link_map = self.spec.contact_link_map(self.side)
            for fin, fmt, raw in items:
                lk = link_map.get(fin, f"{self.spec.side_prefixes[self.side]}{fin}")
                wuji_obs.append(
                    self.from_wuji_packet(fmt, raw, finger=fin, link_name=lk, link_pose_w=link_poses.get(lk))
                )
            groups.append(wuji_obs)

        if q_cmd is not None and q_meas is not None:
            if joint_names is None:
                joint_names, _, _ = self.spec.load_joint_limits(self.side)
            groups.append(self.from_joint_lag(q_cmd, q_meas, joint_names, link_poses=link_poses))

        return self.fuse(*groups)


__all__ = [
    "ContactObservation",
    "JointLagCalibrator",
    "TactileContactBridge",
    "UnifiedTactileSnapshot",
]
