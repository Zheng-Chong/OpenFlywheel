"""Backend-agnostic RobotSpec factories for all G1-D dexterous hands and gripper variants.

Pure Python stdlib (zero Isaac Sim, Omni, PyTorch, or MuJoCo imports) so every simulation
backend and CPU unit test can load complete G1-D robot specs directly from ``Assets/Robots/``
or the repository's ``real2sim/robot/`` contracts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from env.global_configs import ROBOTS_PATH
from env.robot_manager.robot_config import g1d_spec
from env.robot_manager.robot_spec import ActuatorGroup, RobotSpec

REPO_ROBOTS_PATH = Path(__file__).resolve().parents[3] / "real2sim" / "robot"
INSPIRE_FOLLOWER_LIMIT_MARGIN = 0.05

DEXHAND_MODELS: tuple[str, ...] = (
    "g1d_sharpa_wave",
    "g1d_sharpa_wave_w01_se",
    "g1d_wuji_hand2_1",
    "g1d_wuji_hand2_1_with_glove",
    "g1d_wuji_hand2_2",
    "g1d_wuji_hand2_2_with_glove",
)


def _resolve_robot_dir(model: str, directory: str | Path | None = None) -> Path:
    if directory is not None:
        return Path(directory)
    asset_dir = Path(ROBOTS_PATH) / model
    if asset_dir.is_dir():
        return asset_dir
    repo_dir = REPO_ROBOTS_PATH / model
    if repo_dir.is_dir():
        return repo_dir
    return asset_dir


def _load_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing robot contract file: {path}")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _query_frame_mass_overrides(links: list[ET.Element], dynamics: dict[str, Any]) -> dict[str, float]:
    """Massless query frames lacking vendor rigid-body entries get 1e-7 kg instead of importer's 1 kg default."""
    known = {name for data in dynamics.values() for name in (data.get("rigid_bodies") or {})}
    overrides: dict[str, float] = {}
    for link in links:
        name = link.get("name") or ""
        if name in known:
            continue
        mass_el = link.find("inertial/mass")
        if mass_el is not None:
            try:
                if float(mass_el.get("value", "0")) <= 1e-6:
                    overrides[name] = 1e-7
            except ValueError:
                continue
    return overrides


def _apply_urdf_arm_limits(groups: dict[str, ActuatorGroup], root: ET.Element) -> dict[str, ActuatorGroup]:
    """Tighten arm actuator effort/velocity limits using per-joint URDF limits (preserving wrist caps)."""
    arm_limits: dict[str, dict[str, float]] = {}
    for joint in root.findall("joint"):
        jname = joint.get("name") or ""
        if not any(tok in jname for tok in ("_shoulder_", "_elbow_", "_wrist_")):
            continue
        lim = joint.find("limit")
        if lim is None:
            continue
        effort = float(lim.get("effort")) if lim.get("effort") is not None else None
        velocity = float(lim.get("velocity")) if lim.get("velocity") is not None else None
        if effort is not None or velocity is not None:
            arm_limits[jname] = {k: v for k, v in (("effort", effort), ("velocity", velocity)) if v is not None}
    updated = dict(groups)
    updated.pop("gripper", None)
    if "arm" in updated and arm_limits:
        eff_map = {j: v["effort"] for j, v in arm_limits.items() if "effort" in v}
        vel_map = {j: v["velocity"] for j, v in arm_limits.items() if "velocity" in v}
        updated["arm"] = updated["arm"].replace(
            effort_limit_sim=eff_map or updated["arm"].effort_limit_sim,
            velocity_limit_sim=vel_map or updated["arm"].velocity_limit_sim,
        )
    return updated


def _base_init_without_dex1(mobile: bool) -> dict[str, float]:
    return {k: v for k, v in g1d_spec.init_joint_pos(mobile=mobile).items() if "dex1" not in k}


def _arm_groups_without_dex1(mobile: bool, urdf_root: ET.Element) -> dict[str, ActuatorGroup]:
    base_groups = g1d_spec.actuators(mobile=mobile, body_sysid=True)
    return _apply_urdf_arm_limits(base_groups, urdf_root)


def get_dexhand_robot_spec(model: str, directory: str | Path | None = None, *, mobile: bool = True) -> RobotSpec:
    """Build a backend-agnostic ``RobotSpec`` for Sharpa Wave or Wuji 2.1/2.2 variants."""
    if model not in DEXHAND_MODELS:
        raise ValueError(f"Unknown dexhand model {model!r}; expected one of {DEXHAND_MODELS}")
    d = _resolve_robot_dir(model, directory)
    urdf_path = d / "robot.urdf"
    contract = _load_json(d / "model_contract.json")
    runtime_spec = _load_json(d / "runtime_spec.json", required=False)
    dynamics = _load_json(d / "vendor_dynamics.json", required=False)
    source = ET.parse(urdf_path).getroot()

    groups = _arm_groups_without_dex1(mobile=mobile, urdf_root=source)
    init_pos = _base_init_without_dex1(mobile=mobile)

    hand_joints: list[str] = []
    hand_limits: dict[str, dict[str, float]] = {}
    for hand in contract.get("hands", {}).values():
        joints = list(hand.get("joints") or [])
        hand_joints.extend(joints)
        for j in joints:
            init_pos[j] = 0.0
            if j in (hand.get("limits") or {}):
                hand_limits[j] = hand["limits"][j]

    act_spec = runtime_spec.get("actuator") if isinstance(runtime_spec.get("actuator"), dict) else {}
    act_type = str(act_spec.get("type") or ("ideal_pd" if "sharpa" in model else "implicit")).lower()
    has_vendor_drives = any(
        any(bool(attrs) for attrs in (data.get("joints") or {}).values()) for data in dynamics.values()
    )
    stiffness = None if has_vendor_drives else float(act_spec.get("stiffness", 10.0))
    damping = None if has_vendor_drives else float(act_spec.get("damping", 0.5))

    if hand_joints:
        groups["dexhand"] = ActuatorGroup(
            joint_names_expr=hand_joints,
            stiffness=stiffness,
            damping=damping,
            effort_limit_sim={j: float(v["effort"]) for j, v in hand_limits.items() if "effort" in v} or None,
            velocity_limit_sim={j: float(v["velocity"]) for j, v in hand_limits.items() if "velocity" in v} or None,
            actuator_type=act_type,
        )

    exclusions = [tuple(pair) for pair in (contract.get("collision_exclusions") or [])]
    query_masses = _query_frame_mass_overrides(source.findall("link"), dynamics)
    return RobotSpec(
        urdf_path=str(urdf_path),
        actuators=groups,
        init_joint_pos=init_pos,
        fix_base=True,
        disable_gravity=False,
        self_collisions=True,
        filtered_pairs=exclusions,
        finger_pads=None,
        hidden_visuals=["housing_visual.*"],
        link_finishes={pattern: g1d_spec.FINISHES[name] for pattern, name in g1d_spec.LINK_FINISHES.items()},
        query_frame_masses=query_masses,
        extra_metadata={
            "model": model,
            "has_knit_glove": model.endswith("_with_glove"),
            "model_contract_path": str(d / "model_contract.json"),
            "vendor_dynamics_path": str(d / "vendor_dynamics.json") if (d / "vendor_dynamics.json").is_file() else None,
        },
    )


def get_inspire_robot_spec(directory: str | Path | None = None, *, mobile: bool = True) -> RobotSpec:
    """Build a backend-agnostic ``RobotSpec`` for ``g1d_inspire_rh56dftp`` (with 12 passive mimic joints)."""
    d = _resolve_robot_dir("g1d_inspire_rh56dftp", directory)
    urdf_path = d / "robot.urdf"
    contract = _load_json(d / "model_contract.json")
    source = ET.parse(urdf_path).getroot()

    groups = _arm_groups_without_dex1(mobile=mobile, urdf_root=source)
    init_pos = _base_init_without_dex1(mobile=mobile)

    active: list[str] = []
    passive: list[str] = []
    mimic_joints: dict[str, dict[str, Any]] = {}
    contact_links: list[str] = []

    for h in contract.get("hands", {}).values():
        init_pos.update(h.get("initial_rad") or {})
        active.extend(h.get("joints") or [])
        contact_links.extend(h.get("links") or [])
        eff_active = h.get("effective_active_limits") or {}
        for name, m in (h.get("mimic") or {}).items():
            passive.append(name)
            src_lim = eff_active.get(m["joint"]) or (h.get("limits") or {}).get(
                m["joint"], {"lower": 0.0, "upper": 0.0}
            )
            lo, hi = sorted(m["multiplier"] * src_lim[k] + m["offset"] for k in ("lower", "upper"))
            mimic_joints[name] = {
                "joint": m["joint"],
                "multiplier": float(m["multiplier"]),
                "offset": float(m["offset"]),
                "lower": float(lo - INSPIRE_FOLLOWER_LIMIT_MARGIN),
                "upper": float(hi + INSPIRE_FOLLOWER_LIMIT_MARGIN),
            }

    if active:
        groups["inspire_active"] = ActuatorGroup(
            joint_names_expr=active, stiffness=3.0, damping=0.15, effort_limit_sim=1.0, velocity_limit_sim=2.0
        )
    if passive:
        groups["inspire_passive"] = ActuatorGroup(
            joint_names_expr=passive, stiffness=0.0, damping=0.0, effort_limit_sim=1.0, velocity_limit_sim=None
        )

    exclusions = [tuple(pair) for pair in (contract.get("collision_exclusions") or [])]
    return RobotSpec(
        urdf_path=str(urdf_path),
        actuators=groups,
        init_joint_pos=init_pos,
        fix_base=True,
        disable_gravity=False,
        self_collisions=True,
        filtered_pairs=exclusions,
        finger_pads=None,
        hidden_visuals=["housing_visual.*"],
        link_finishes={pattern: g1d_spec.FINISHES[name] for pattern, name in g1d_spec.LINK_FINISHES.items()},
        mimic_joints=mimic_joints,
        contact_links=sorted(set(contact_links)),
        extra_metadata={
            "model": "g1d_inspire_rh56dftp",
            "model_contract_path": str(d / "model_contract.json"),
        },
    )


def get_aurora_robot_spec(directory: str | Path | None = None, *, mobile: bool = False) -> RobotSpec:
    """Build a backend-agnostic ``RobotSpec`` for ``g1d_aurora_lite_ws``."""
    d = _resolve_robot_dir("g1d_aurora_lite_ws", directory)
    urdf_path = d / "g1d_aurora_lite_ws.urdf"
    physics = _load_json(d / "physics_contract.json")

    groups = dict(g1d_spec.actuators(mobile=mobile))
    groups["gripper"] = ActuatorGroup(
        joint_names_expr=[".*_aurora_.*_jaw_joint"],
        stiffness=1e4,
        damping=100.0,
        effort_limit_sim=40.0,
        velocity_limit_sim=0.07,
    )
    init_pos = _base_init_without_dex1(mobile=mobile)
    init_pos[".*_aurora_.*_jaw_joint"] = 0.0425

    pairs = [(a, b) for a, others in (physics.get("filtered_pairs") or {}).items() for b in others]
    pairs += [tuple(p) for p in (physics.get("additional_internal_slider_carrier_pairs") or [])]
    return RobotSpec(
        urdf_path=str(urdf_path),
        actuators=groups,
        init_joint_pos=init_pos,
        fix_base=True,
        disable_gravity=True,
        self_collisions=bool(physics.get("robot_self_collision_enabled", True)),
        filtered_pairs=pairs,
        finger_pads=None,
        hidden_visuals=["housing_visual.*"],
        link_finishes={pattern: g1d_spec.FINISHES[name] for pattern, name in g1d_spec.LINK_FINISHES.items()},
        extra_metadata={
            "model": "g1d_aurora_lite_ws",
            "physics_contract_path": str(d / "physics_contract.json"),
        },
    )
