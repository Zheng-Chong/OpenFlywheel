"""Thin backward-compatible re-export facade for ``scripts.dexhands.hand_registry``.

All canonical definitions of ``DexHandSpec``, ``DexHandRegistry``, built-in hand
specs (``SHARPA_WAVE_SPEC``, ``WUJI_HAND2_2_SPEC``, ``WUJI_HAND2_1_SPEC``,
``INSPIRE_RH56DFTP_SPEC``), and registry helpers live in
``scripts/dexhands/hand_registry.py``.
"""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.dexhands.hand_registry import (  # noqa: E402
    DEXHAND_FINGERS,
    DEXHAND_GRASP_TYPES,
    DEXHAND_HAND_SIDES,
    DEXHAND_REGISTRY,
    INSPIRE_RH56DFTP_SPEC,
    ROOT,
    SHARPA_WAVE_SPEC,
    WUJI_HAND2_1_SPEC,
    WUJI_HAND2_2_SPEC,
    CapsuleSpec,
    DexHandRegistry,
    DexHandSpec,
    SynergyPoseTemplate,
    get_dexhand_spec,
    is_dexhand_gripper,
    list_dexhand_specs,
    load_dexhand_joint_limits,
    register_dexhand_spec,
    resolve_robot_dir,
)

__all__ = [
    "DEXHAND_FINGERS",
    "DEXHAND_GRASP_TYPES",
    "DEXHAND_HAND_SIDES",
    "DEXHAND_REGISTRY",
    "INSPIRE_RH56DFTP_SPEC",
    "ROOT",
    "SHARPA_WAVE_SPEC",
    "WUJI_HAND2_1_SPEC",
    "WUJI_HAND2_2_SPEC",
    "CapsuleSpec",
    "DexHandRegistry",
    "DexHandSpec",
    "SynergyPoseTemplate",
    "get_dexhand_spec",
    "is_dexhand_gripper",
    "list_dexhand_specs",
    "load_dexhand_joint_limits",
    "register_dexhand_spec",
    "resolve_robot_dir",
]
