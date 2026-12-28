"""Robot physics shared by the simulation backends, without simulator imports.

A robot config module (env/robot_manager/robot_config/<name>.py) builds the IsaacLab ArticulationCfg from it; the MuJoCo,
Genesis, and future backends build their models from the same spec (env/robot_manager/robot_config/specs.py), so every
backend drives the joints alike.
"""

from dataclasses import dataclass, field, fields, replace
from typing import Any


@dataclass(frozen=True)
class ActuatorGroup:
    """Joint-space PD drive of the joints matching `joint_names_expr` (IsaacLab ImplicitActuatorCfg fields)."""

    joint_names_expr: list[str]
    stiffness: float | None
    damping: float | None
    effort_limit_sim: float | dict[str, float] | None = None
    velocity_limit_sim: float | dict[str, float] | None = None
    armature: float | None = None
    actuator_type: str = "implicit"  # "implicit" | "ideal_pd"

    def replace(self, **changes):
        return replace(self, **changes)

    def as_kwargs(self):
        """Fields for ImplicitActuatorCfg; unset optional fields and backend-neutral metadata are omitted."""
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "actuator_type"}
        return {k: v for k, v in values.items() if v is not None}


@dataclass(frozen=True)
class RobotSpec:
    urdf_path: str
    actuators: dict[str, ActuatorGroup]
    init_joint_pos: dict[str, float]  # {joint name pattern: value}
    fix_base: bool = True
    disable_gravity: bool = False
    self_collisions: bool = True
    filtered_pairs: list[tuple[str, str]] = field(default_factory=list)  # links that never collide
    finger_pads: dict[str, str] | None = None  # {finger joint: pad link} for the grip force
    hidden_visuals: list[str] = field(default_factory=list)  # regexes on URDF <visual name>: not rendered
    # {link name regex: PreviewSurface fields (diffuse_color, metallic, roughness)} replacing the URDF colours
    link_finishes: dict[str, dict] = field(default_factory=dict)
    # Optional dexterous-hand / multi-backend extensions (pure data, zero simulator imports)
    mimic_joints: dict[str, dict[str, Any]] = field(default_factory=dict)
    contact_links: list[str] = field(default_factory=list)
    query_frame_masses: dict[str, float] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def replace(self, **changes):
        return replace(self, **changes)
