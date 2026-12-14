"""Shared pure-Python & USD helpers across G1-D robot_config variants."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

_SHARPA_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_WUJI_FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
_INSPIRE_FOUR_FINGERS = ("little", "ring", "middle", "index")


def native_contact_links(model: str) -> dict[str, list[str]]:
    """Canonical per-side contact link names for each G1-D dexterous hand model."""
    if model in ("g1d_sharpa_wave", "g1d_sharpa_wave_w01_se"):
        return {side: [f"{side}_{finger}_elastomer" for finger in _SHARPA_FINGERS] for side in ("left", "right")}
    if model in ("g1d_wuji_hand2_1", "g1d_wuji_hand2_1_with_glove"):
        return {
            side: [f"{prefix}{finger}_distal" for finger in _WUJI_FINGERS]
            for side, prefix in (("left", "l_"), ("right", "r_"))
        }
    if model in ("g1d_wuji_hand2_2", "g1d_wuji_hand2_2_with_glove"):
        return {
            side: [f"{prefix}{finger}_tip_sensor_frame" for finger in _WUJI_FINGERS]
            for side, prefix in (("left", "l_"), ("right", "r_"))
        }
    if model == "g1d_inspire_rh56dftp":
        return {
            side: [f"{side}_{finger}_2" for finger in _INSPIRE_FOUR_FINGERS]
            + [side + ("_thumb_3" if side == "left" else "_thumb_4"), f"{side}_inspire_base_link"]
            for side in ("left", "right")
        }
    raise ValueError(f"Unknown dexterous hand model for native contact links: {model!r}")


def dexhand_usd_dir(directory: Path, model: str) -> str:
    """Writable USD cache dir for a dexhand URDF, PID-isolated when asset storage is read-only or frozen."""
    try:
        is_frozen = (stat.S_IMODE(directory.stat().st_mode) & 0o222) == 0
    except OSError:
        is_frozen = False
    if is_frozen:
        return str(Path(tempfile.gettempdir()) / f"ofw_robot_usd_{model}_{os.getpid()}")
    usd_dir = directory / "usd"
    if (usd_dir.is_dir() and os.access(usd_dir, os.W_OK)) or (not usd_dir.exists() and os.access(directory, os.W_OK)):
        return str(usd_dir)
    return str(Path(tempfile.gettempdir()) / f"ofw_robot_usd_{model}_{os.getpid()}")


def apply_urdf_arm_limits(config: Any, urdf_root: ET.Element) -> None:
    """Populate per-joint arm effort/velocity limits from a URDF while preserving G1-D gains."""
    arm_patterns = config.actuators["arm"].joint_names_expr
    arm_joints = [
        joint
        for joint in urdf_root.findall("joint")
        if joint.get("type") != "fixed"
        and any(re.fullmatch(pattern, joint.get("name") or "") for pattern in arm_patterns)
    ]
    config.actuators["arm"].effort_limit_sim = {
        joint.get("name"): float(joint.find("limit").get("effort")) for joint in arm_joints
    }
    config.actuators["arm"].velocity_limit_sim = {
        joint.get("name"): float(joint.find("limit").get("velocity")) for joint in arm_joints
    }


def strip_dex1_gripper(config: Any, *, pop_actuator: bool = True) -> None:
    """Drop inherited Dex1-1 finger joints from init_state and optionally remove the gripper actuator."""
    config.init_state.joint_pos = {k: v for k, v in config.init_state.joint_pos.items() if "dex1" not in k}
    if pop_actuator:
        config.actuators.pop("gripper", None)


def apply_filtered_pairs(
    prim: Any,
    pairs: Iterable[tuple[str, str]],
    *,
    label: str = "collision",
    validate: bool = True,
) -> None:
    """Apply UsdPhysics.FilteredPairsAPI relationships for every `(first, second)` link pair."""
    from pxr import UsdPhysics

    for first, second in pairs:
        a, b = prim.GetChild(first), prim.GetChild(second)
        if validate and (
            not a or not b or (hasattr(a, "IsValid") and not a.IsValid()) or (hasattr(b, "IsValid") and not b.IsValid())
        ):
            raise ValueError(f"Invalid {label} pair: {first}, {second}")
        UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel().AddTarget(b.GetPath())


def bind_g1d_body_material(
    prim_path: str,
    visuals: Any,
    link_name: str,
    *,
    materials_cfg: Mapping[str, Any],
    link_materials: Mapping[str, str],
    cache: dict[str, str],
    sim_utils_mod: Any,
) -> bool:
    """Bind the standard G1-D PBR body finish for `link_name` if its name matches `link_materials`."""
    key = next((mat for pattern, mat in link_materials.items() if re.fullmatch(pattern, link_name)), None)
    if key is None:
        return False
    path = cache.get(key)
    if path is None:
        material_cfg = materials_cfg[key]
        path = f"{prim_path}/Looks/{key}"
        material_cfg.func(path, material_cfg)
        cache[key] = path
    visuals.SetInstanceable(False)
    sim_utils_mod.bind_visual_material(str(visuals.GetPath()), path)
    return True
