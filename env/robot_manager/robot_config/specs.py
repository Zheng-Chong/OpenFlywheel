"""Unified backend-agnostic RobotSpec registry covering all 11 G1-D robot variants."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from env.robot_manager.robot_config import dexhand_spec, g1d_spec
from env.robot_manager.robot_spec import RobotSpec

ROBOT_SPEC_REGISTRY: dict[str, Callable[..., RobotSpec]] = {
    "g1d": partial(g1d_spec.get_robot_spec, mobile=True),
    "g1d_mobile": partial(g1d_spec.get_robot_spec, mobile=True),
    "g1_d_calibrated": partial(g1d_spec.get_robot_spec, mobile=False, calibration="calibrated"),
    "g1d_sharpa_wave": partial(dexhand_spec.get_dexhand_robot_spec, "g1d_sharpa_wave"),
    "g1d_sharpa_wave_w01_se": partial(dexhand_spec.get_dexhand_robot_spec, "g1d_sharpa_wave_w01_se"),
    "g1d_wuji_hand2_1": partial(dexhand_spec.get_dexhand_robot_spec, "g1d_wuji_hand2_1"),
    "g1d_wuji_hand2_1_with_glove": partial(dexhand_spec.get_dexhand_robot_spec, "g1d_wuji_hand2_1_with_glove"),
    "g1d_wuji_hand2_2": partial(dexhand_spec.get_dexhand_robot_spec, "g1d_wuji_hand2_2"),
    "g1d_wuji_hand2_2_with_glove": partial(dexhand_spec.get_dexhand_robot_spec, "g1d_wuji_hand2_2_with_glove"),
    "g1d_inspire_rh56dftp": dexhand_spec.get_inspire_robot_spec,
    "g1d_aurora_lite_ws": dexhand_spec.get_aurora_robot_spec,
}


def list_robot_specs() -> tuple[str, ...]:
    return tuple(sorted(ROBOT_SPEC_REGISTRY.keys()))


def get_robot_spec(robot_name: str, **kwargs) -> RobotSpec:
    if robot_name not in ROBOT_SPEC_REGISTRY:
        raise NotImplementedError(
            f"robot {robot_name!r} has no registered RobotSpec; supported: {list(list_robot_specs())}"
        )
    return ROBOT_SPEC_REGISTRY[robot_name](**kwargs)
