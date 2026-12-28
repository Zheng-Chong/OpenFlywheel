"""Dexterous-hand collection policy: every dexhand collection runs the optimized expert path.

collect.py and run_batch.py call `evaluate()` before any simulation starts. On a dexterous-hand embodiment
(Sharpa Wave, Wuji 2.1/2.2, Inspire, or any hand added with `hand_registry.register_dexhand_spec`):

- a legacy dexhand plugin that has an optimized replacement is refused (the error names the replacement);
- a plugin that is not a known dexhand plugin is refused (a dex1_1 gripper expert cannot drive a dexterous hand);
- `OFW_EXPERT_MODE=baseline` is refused for collection (baseline exists only for A/B benchmarks);
- a legacy plugin without an optimized replacement yet runs, with a warning;
- an optimized plugin whose scene changed under it (PENDING_PLUGINS) is refused until it is re-adapted.

`--allow-legacy-dexhand` / `--allow-baseline-expert` override the refusals for deliberate experiments; the decision
(hand, plugin status, expert mode, overrides) is written to collection_config.json under "dexhand".

Adding a hand or a plugin: register the hand spec in scripts/dexhands/hand_registry.py, put an optimized plugin
(one that calls `resolve_expert_mode()`) in OPTIMIZED_PLUGINS below, and move superseded plugins to
LEGACY_PLUGINS. scripts/datagen/test_dexhand_policy.py fails when a dexhand plugin is left unclassified.
See .agents/skills/ofw-dexhand-expert/SKILL.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
POLICY_VERSION = 1
EXPERT_MODE_ENV = "OFW_EXPERT_MODE"
EXPERT_MODES = ("optimized", "baseline")
ANY_HAND = "*"

# plugin -> hands it supports (registry names; ANY_HAND resolves the spec at runtime from the robot).
OPTIMIZED_PLUGINS: dict[str, tuple[str, ...]] = {
    "g1d_pick_anything_affordance": (ANY_HAND,),
    "g1d_place_anything_affordance": (ANY_HAND,),
    "g1d_put_anything_in_affordance": (ANY_HAND,),
    "g1d_pick_anything_sharpa_wave": ("sharpa_wave",),
    "g1d_place_anything_sharpa_wave": ("sharpa_wave",),
    "g1d_put_anything_in_sharpa_wave": ("sharpa_wave",),
    "g1d_handover_anything_sharpa_wave": ("sharpa_wave",),
    "g1d_pick_beverage_row_sharpa": ("sharpa_wave",),
    "g1d_place_beverage_sharpa": ("sharpa_wave",),
    "g1d_pour_beans_plus_sharpa_wave": ("sharpa_wave",),
    "g1d_pour_water_bottle_cup_sharpa": ("sharpa_wave",),
    "g1d_place_water_cup_sharpa": ("sharpa_wave",),
    "g1d_pick_pyramid_bottle_sharpa": ("sharpa_wave",),
    "g1d_pick_anything_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_place_anything_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_put_anything_in_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_handover_anything_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_place_block_on_mark_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_line_up_blocks_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_build_block_tower_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_build_block_pattern_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_pick_named_block_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_stack_block_on_block_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_rotate_block_parallel_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_put_block_in_tray_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_sort_blocks_by_color_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_sort_blocks_by_shape_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_push_block_to_zone_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_assemble_block_arch_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_copy_block_row_by_card_wuji_hand2_1": ("wuji_hand2_1", "wuji_hand2_2"),
    "g1d_pick_named_block_sharpa_wave": ("sharpa_wave",),
    "g1d_place_block_on_mark_sharpa_wave": ("sharpa_wave",),
    "g1d_put_block_in_tray_sharpa_wave": ("sharpa_wave",),
    "g1d_rotate_block_parallel_sharpa_wave": ("sharpa_wave",),
    "g1d_stack_block_on_block_sharpa_wave": ("sharpa_wave",),
    "g1d_line_up_blocks_sharpa_wave": ("sharpa_wave",),
    "g1d_sort_blocks_by_color_sharpa_wave": ("sharpa_wave",),
    "g1d_sort_blocks_by_shape_sharpa_wave": ("sharpa_wave",),
    "g1d_build_block_tower_sharpa_wave": ("sharpa_wave",),
    "g1d_build_block_pattern_sharpa_wave": ("sharpa_wave",),
    "g1d_push_block_to_zone_sharpa_wave": ("sharpa_wave",),
    "g1d_assemble_block_arch_sharpa_wave": ("sharpa_wave",),
    "g1d_copy_block_row_by_card_sharpa_wave": ("sharpa_wave",),
}

# Optimized experts whose scene changed under them: refused (like legacy) until re-adapted and re-validated on GPU.
PENDING_ADAPTATION = "scene geometry changed; task expert pending re-adaptation"
PENDING_PLUGINS: dict[str, str] = {}

# legacy plugin -> optimized replacement (None: no optimized expert for that task yet, runs with a warning).
LEGACY_PLUGINS: dict[str, str | None] = {
    "g1d_pick_anything_sharpa": "g1d_pick_anything_sharpa_wave",
    "g1d_place_anything_sharpa": "g1d_place_anything_sharpa_wave",
    "g1d_put_anything_in_sharpa": "g1d_put_anything_in_sharpa_wave",
    "g1d_handover_anything_sharpa": "g1d_handover_anything_sharpa_wave",
    "g1d_pour_beans_plus_sharpa": "g1d_pour_beans_plus_sharpa_wave",
}


class DexhandPolicyError(RuntimeError):
    """The requested collection would bypass the optimized dexhand expert path."""


@dataclass
class Decision:
    hand: str | None
    plugin: str
    status: str  # optimized | pending_adaptation | legacy | legacy_no_replacement | unclassified | not_dexhand
    expert_mode: str
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    overrides: dict[str, bool] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def record(self) -> dict[str, Any]:
        """JSON-able summary for collection_config.json["dexhand"]."""
        return dict(
            policy_version=POLICY_VERSION,
            hand=self.hand,
            plugin=self.plugin,
            status=self.status,
            expert_mode=self.expert_mode,
            overrides=dict(self.overrides),
            warnings=list(self.warnings),
        )


def _plugin_short(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def resolve_expert_mode(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    mode = str(env.get(EXPERT_MODE_ENV, "optimized") or "optimized").strip().lower()
    if mode not in EXPERT_MODES:
        raise DexhandPolicyError(f"{EXPERT_MODE_ENV} must be one of {EXPERT_MODES}, got {mode!r}")
    return mode


def _find_robot_name(node: Any) -> str | None:
    if isinstance(node, Mapping):
        if isinstance(node.get("robot_name"), str):
            return node["robot_name"]
        for value in node.values():
            found = _find_robot_name(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_robot_name(value)
            if found:
                return found
    return None


def _registry():
    from scripts.dexhands import hand_registry

    return hand_registry


def hand_for_robot_name(robot_name: str | None) -> str | None:
    """Registry name of a dexhand robot model / alias, or None for non-dexhand robots (e.g. dex1_1)."""
    if not robot_name:
        return None
    reg = _registry()
    if not reg.is_dexhand_gripper(robot_name):
        return None
    return reg.get_dexhand_spec(robot_name).name


def detect_hand(env_cfg: str, root: Path = ROOT) -> str | None:
    """Dexhand registry name driven by env_cfg/<env_cfg>.yml (its robot config's robot_name), else None."""
    import yaml

    path = root / "env_cfg" / f"{env_cfg}.yml"
    if not path.exists():
        return None
    cfg = yaml.safe_load(path.read_text()) or {}
    robot = (cfg.get("config") or {}).get("robot")
    robot_name = None
    if isinstance(robot, str):
        robot_path = root / "env_cfg" / "robot" / f"{robot}.yml"
        if robot_path.exists():
            robot_name = _find_robot_name(yaml.safe_load(robot_path.read_text()) or {})
        robot_name = robot_name or robot
    return hand_for_robot_name(robot_name)


def optimized_plugins_for(task: str, hand: str | None) -> list[str]:
    """Optimized plugins of `task` that support `hand`."""
    return sorted(
        name
        for name, hands in OPTIMIZED_PLUGINS.items()
        if name.startswith(task) and (ANY_HAND in hands or hand in hands)
    )


def evaluate(
    task: str,
    plugin: str | None,
    env_cfg: str,
    *,
    allow_legacy: bool = False,
    allow_baseline: bool = False,
    environ: Mapping[str, str] | None = None,
    hand: str | None | object = ...,
) -> Decision:
    """Decide whether this collection may run; see the module docstring."""
    name = _plugin_short(plugin or task)
    mode = resolve_expert_mode(environ)
    if hand is ...:
        hand = detect_hand(env_cfg)
    overrides = {"allow_legacy_dexhand": bool(allow_legacy), "allow_baseline_expert": bool(allow_baseline)}
    if name in OPTIMIZED_PLUGINS:
        status = "optimized"
    elif name in PENDING_PLUGINS:
        status = "pending_adaptation"
    elif name in LEGACY_PLUGINS:
        status = "legacy" if LEGACY_PLUGINS[name] else "legacy_no_replacement"
    elif hand is None:
        status = "not_dexhand"
    else:
        status = "unclassified"
    d = Decision(hand=hand, plugin=name, status=status, expert_mode=mode, overrides=overrides)

    if status == "optimized":
        hands = OPTIMIZED_PLUGINS[name]
        if hand is not None and ANY_HAND not in hands and hand not in hands:
            d.warnings.append(f"plugin {name} targets {', '.join(hands)} but {env_cfg} drives {hand}")
        if mode == "baseline" and hand is not None:
            msg = (
                f"{EXPERT_MODE_ENV}=baseline runs the pre-optimization expert; baseline is for A/B benchmarks only "
                "(pass --allow-baseline-expert to collect with it anyway)"
            )
            if allow_baseline:
                d.warnings.append(msg)
            else:
                d.error = msg
    elif status == "legacy":
        msg = (
            f"{name} is a legacy dexhand expert; collect with the optimized --plugin {LEGACY_PLUGINS[name]} "
            "(see its docstring for the env cfg), or pass --allow-legacy-dexhand"
        )
        if allow_legacy:
            d.warnings.append(msg)
        else:
            d.error = msg
    elif status == "pending_adaptation":
        msg = (
            f"{name} is waiting for scene adaptation ({PENDING_PLUGINS[name]}); "
            "pass --allow-legacy-dexhand only to debug it"
        )
        if allow_legacy:
            d.warnings.append(msg)
        else:
            d.error = msg
    elif status == "legacy_no_replacement":
        d.warnings.append(f"{name} has no optimized dexhand expert yet; running the legacy expert")
    elif status == "unclassified":
        options = optimized_plugins_for(task, hand)
        hint = f"use --plugin {' / '.join(options)}" if options else "no optimized plugin exists for this task yet"
        msg = (
            f"{env_cfg} drives the dexterous hand {hand} but plugin {name} is not a dexhand expert ({hint}); "
            "pass --allow-legacy-dexhand to run it anyway"
        )
        if allow_legacy:
            d.warnings.append(msg)
        else:
            d.error = msg
    return d


def enforce(task: str, plugin: str | None, env_cfg: str, *, prefix: str = "[datagen]", **kwargs: Any) -> Decision:
    """evaluate() and print warnings; raise SystemExit with the refusal message."""
    try:
        d = evaluate(task, plugin, env_cfg, **kwargs)
    except DexhandPolicyError as err:
        raise SystemExit(f"{prefix} {err}") from err
    for warning in d.warnings:
        print(f"{prefix} dexhand policy: {warning}", flush=True)
    if not d.ok:
        raise SystemExit(f"{prefix} dexhand policy: {d.error}")
    return d


__all__ = [
    "ANY_HAND",
    "EXPERT_MODES",
    "EXPERT_MODE_ENV",
    "LEGACY_PLUGINS",
    "OPTIMIZED_PLUGINS",
    "PENDING_PLUGINS",
    "POLICY_VERSION",
    "Decision",
    "DexhandPolicyError",
    "detect_hand",
    "enforce",
    "evaluate",
    "hand_for_robot_name",
    "optimized_plugins_for",
    "resolve_expert_mode",
]
