"""Real-robot G1-D body dynamics calibration (chassis, lift column, and waist).

Parameters follow Unitree's official SDK2 (`include/unitree/robot/g1/agv/g1_agv_client.hpp`,
`example/g1/g1d/g1d_waist_example.cpp`, `g1d_arm_example.cpp`), official URDF (`unitree_ros`
`robots/g1_d_description/g1_d_with_dex1_1.urdf`), and real-robot system identification published in
`unitreerobotics/unitree_sim_isaaclab` (`robots/sysid/g1d.py`, `action_provider/base_response.py`,
`robots/unitree_g1d.py`; real G1-D identified 2026-11-13 on two floors and 2026-11-23):

- Mobile base linear velocity (`vx`, AgvClient.Move `[-1.5, 1.5]` m/s):
  `delay=0.14 s`, `gain=1.0`, `accel=0.35 m/s^2`, `decel=1.2 m/s^2`, `tau=0.02 s`.
- Mobile base angular velocity (`vyaw`, AgvClient.Move `[-0.6, 0.6]` rad/s):
  `delay=0.10 s`, `gain=0.97`, `accel=1.8 rad/s^2`, `decel=4.0 rad/s^2`, `tau=0.02 s`.
- Lift column (`LZ_mt_Joint`, `LZ_it_Joint`, 0..0.21 m each, 0.42 m total):
  `lift_max_speed=0.077 m/s` (AgvClient.HeightAdjust nominal 76.5 mm/s), `delay=0`, `tau=0`,
  rate-limited in the controller with `lift_lead=0.01 m` anti-windup and Unitree's stable drive gains
  (`kp=1e5`, `kd=1e3`, `effort=5000 N`, solver `vel=1.0 m/s`) to avoid PhysX stiff-drive + low-vel-limit instability.
- Waist yaw (`torso_Joint`, motor 12, axis Z, ±2.7053 rad):
  URDF `effort=30 N*m`, `vel=5.0 rad/s`; SDK/unirobot PD `kp=80.0 N*m/rad`, `kd=3.0 N*m*s/rad`.
- Waist pitch (`Yaw_Joint`, motor 14, `rt/waistpitchcmd`, axis Y, -0.04363..2.3562 rad):
  URDF `effort=80 N*m`, `vel=5.0 rad/s`; SDK/unirobot PD `kp=500.0 N*m/rad`, `kd=12.0 N*m*s/rad`.

Set `body_sysid: false` in the robot YAML or `OFW_G1D_SYSID=0` (fallback `UNITREE_SIM_ALIGN=0`) to revert to
ideal instantaneous chassis velocity and legacy stiff waist/lift actuators for historical replay.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping
from dataclasses import dataclass
import os
from typing import Any

_FALSY = {"0", "false", "off", "no"}
_TRUTHY = {"1", "true", "on", "yes"}


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return bool(value)
    text = str(value).strip().lower()
    if text in _FALSY:
        return False
    if text in _TRUTHY:
        return True
    raise ValueError(f"invalid boolean value for body_sysid: {value!r}")


def resolve_body_sysid(cfg: Mapping[str, Any] | None = None, *, default: bool = True) -> bool:
    """Resolve whether real-robot G1-D body sysid is enabled.

    Precedence:
    1. Explicit `body_sysid` key in robot YAML/config dict.
    2. Environment variable `OFW_G1D_SYSID` (fallback: `UNITREE_SIM_ALIGN`).
    3. `default` (True).
    """
    if isinstance(cfg, Mapping) and cfg.get("body_sysid") is not None:
        return _parse_bool(cfg["body_sysid"])
    for env_key in ("OFW_G1D_SYSID", "UNITREE_SIM_ALIGN"):
        raw = os.environ.get(env_key)
        if raw is not None and raw.strip() != "":
            return _parse_bool(raw)
    return default


@dataclass(frozen=True)
class AxisResponse:
    """Response model of one velocity axis (m/s or rad/s)."""

    delay: float = 0.0  # [s] command dead time
    gain: float = 1.0  # steady-state velocity gain
    accel: float | None = None  # [unit/s^2] rate limit while speeding up (None = unlimited)
    decel: float | None = None  # [unit/s^2] rate limit while slowing down or reversing
    tau: float = 0.0  # [s] first-order lag time constant (0 = none)
    accel_neg: float | None = None
    decel_neg: float | None = None


def slew(
    cur: float,
    target: float,
    accel: float | None,
    decel: float | None,
    dt: float,
    accel_neg: float | None = None,
    decel_neg: float | None = None,
) -> float:
    """Move `cur` toward `target` using `accel` when speeding up and `decel` when slowing down or reversing."""
    speeding_up = abs(target) > abs(cur) and (cur == 0.0 or (target > 0) == (cur > 0))
    if speeding_up:
        limit = accel_neg if (target < 0 and accel_neg is not None) else accel
    else:
        limit = decel_neg if (cur < 0 and decel_neg is not None) else decel
    if limit is None:
        return float(target)
    step = float(limit) * float(dt)
    return float(cur + max(-step, min(step, target - cur)))


class AxisResponseSim:
    """command -> dead time -> gain -> asymmetric accel/decel limit -> first-order lag."""

    def __init__(self, params: AxisResponse, dt: float | None = None):
        self.p = params
        self._dt: float | None = None
        self._delay_steps = 0
        self._k = 1.0
        self._queue: collections.deque[float] = collections.deque()
        self.r = 0.0
        self.y = 0.0
        if dt is not None:
            self._configure(dt)

    def _configure(self, dt: float) -> None:
        dt = float(dt)
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        self._dt = dt
        self._delay_steps = max(0, int(round(self.p.delay / dt)))
        self._k = 1.0 if self.p.tau <= 0.0 else min(1.0, dt / self.p.tau)
        self.reset()

    def reset(self) -> None:
        self._queue = collections.deque([0.0] * self._delay_steps)
        self.r = 0.0
        self.y = 0.0

    def step(self, cmd: float, dt: float | None = None) -> float:
        step_dt = self._dt if dt is None else float(dt)
        if step_dt is None:
            raise ValueError("AxisResponseSim.step requires dt when not configured at init")
        if self._dt is None or abs(step_dt - self._dt) > 1e-9:
            self._configure(step_dt)
        self._queue.append(float(cmd))
        u = self.p.gain * self._queue.popleft()
        p = self.p
        self.r = slew(self.r, u, p.accel, p.decel, step_dt, p.accel_neg, p.decel_neg)
        self.y += (self.r - self.y) * self._k
        return self.y


@dataclass(frozen=True)
class G1DBodySysID:
    """Complete G1-D body (chassis, lift, waist) dynamics parameters."""

    identified: bool
    linear: AxisResponse
    angular: AxisResponse
    lift: AxisResponse
    lift_max_speed: float  # [m/s]
    lift_lead: float | None  # [m] max target lead over measured lift height (None = disabled)
    base_limits: tuple[float, float]  # (vx_max [m/s], vyaw_max [rad/s])
    base_lead: tuple[float, float, float]  # (lead_x [m], lead_y [m], lead_yaw [rad])
    odom_latency: float  # [s] reference telemetry latency on real robot
    # Waist & lift actuator gains (disable_gravity=True in g1d_spec)
    waist_yaw_stiffness: float  # torso_Joint [N*m/rad]
    waist_yaw_damping: float  # torso_Joint [N*m*s/rad]
    waist_yaw_effort_limit: float  # torso_Joint [N*m]
    waist_yaw_velocity_limit: float  # torso_Joint [rad/s]
    waist_pitch_stiffness: float  # Yaw_Joint [N*m/rad]
    waist_pitch_damping: float  # Yaw_Joint [N*m*s/rad]
    waist_pitch_effort_limit: float  # Yaw_Joint [N*m]
    waist_pitch_velocity_limit: float  # Yaw_Joint [rad/s]
    waist_armature: float | None  # [kg*m^2]
    lift_stiffness: float  # LZ_*_Joint [N/m]
    lift_damping: float  # LZ_*_Joint [N*s/m]
    lift_effort_limit: float  # LZ_*_Joint [N]
    lift_velocity_limit: float  # per-stage solver velocity limit [m/s]
    source: str


G1D_BODY_SYSID = G1DBodySysID(
    identified=True,
    linear=AxisResponse(delay=0.14, gain=1.0, accel=0.35, decel=1.2, tau=0.02),
    angular=AxisResponse(delay=0.10, gain=0.97, accel=1.8, decel=4.0, tau=0.02),
    lift=AxisResponse(delay=0.0, gain=1.0, accel=None, decel=None, tau=0.0),
    lift_max_speed=0.077,
    lift_lead=0.01,
    base_limits=(1.5, 0.6),
    base_lead=(0.02, 0.02, 0.05),
    odom_latency=0.105,
    waist_yaw_stiffness=80.0,
    waist_yaw_damping=3.0,
    waist_yaw_effort_limit=30.0,
    waist_yaw_velocity_limit=5.0,
    waist_pitch_stiffness=500.0,
    waist_pitch_damping=12.0,
    waist_pitch_effort_limit=80.0,
    waist_pitch_velocity_limit=5.0,
    waist_armature=0.01,
    lift_stiffness=1e5,
    lift_damping=1e3,
    lift_effort_limit=5000.0,
    lift_velocity_limit=1.0,
    source="Unitree unitree_sdk2 + unitree_ros + unitree_sim_isaaclab G1D_SYSID (2026-11-13 / 2026-11-23)",
)

G1D_BODY_IDEAL = G1DBodySysID(
    identified=False,
    linear=AxisResponse(),
    angular=AxisResponse(),
    lift=AxisResponse(),
    lift_max_speed=0.0765,
    lift_lead=None,
    base_limits=(1.5, 0.6),
    base_lead=(0.01, 0.01, 0.02),
    odom_latency=0.0,
    waist_yaw_stiffness=1e6,
    waist_yaw_damping=1e4,
    waist_yaw_effort_limit=1e4,
    waist_yaw_velocity_limit=5.0,
    waist_pitch_stiffness=1e6,
    waist_pitch_damping=1e4,
    waist_pitch_effort_limit=1e4,
    waist_pitch_velocity_limit=5.0,
    waist_armature=None,
    lift_stiffness=1e6,
    lift_damping=1e4,
    lift_effort_limit=1e4,
    lift_velocity_limit=0.0765 / 2,
    source="legacy ideal response (body_sysid=false / OFW_G1D_SYSID=0)",
)


def body_sysid_profile(enabled: bool = True) -> G1DBodySysID:
    return G1D_BODY_SYSID if enabled else G1D_BODY_IDEAL


def expected_axis_displacement(cmd: float, duration: float, params: AxisResponse, dt: float = 1 / 300) -> float:
    """Integrate AxisResponseSim over `duration` seconds at constant `cmd` from rest (for tests & probes)."""
    sim = AxisResponseSim(params, dt=dt)
    steps = max(0, int(round(duration / dt)))
    disp = 0.0
    for _ in range(steps):
        disp += sim.step(cmd, dt) * dt
    return disp
