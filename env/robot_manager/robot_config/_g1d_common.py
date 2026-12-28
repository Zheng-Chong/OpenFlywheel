"""Shared pure-Python & USD helpers across G1-D robot_config variants."""

from __future__ import annotations

import ast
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


# Geometry-free URDF frames. Isaac's URDF importer logs "No mass specified" and
# defaults each one to 1 kg, which the 5 N·m wrist pitch motor cannot hold.
QUERY_FRAME_SUFFIXES = ("_tip", "_fingertip", "_wrist_imu_frame")
QUERY_FRAME_PLACEHOLDER_MASS_KG = 1e-7
QUERY_FRAME_PLACEHOLDER_INERTIA = (1e-7, 1e-7, 1e-7)


def link_inertial_mass(link: ET.Element) -> float | None:
    """Positive `<inertial><mass>` from a URDF link, else None.

    None means the importer will invent 1 kg. A present positive mass, including
    the 1e-6 kg Sharpa fingertip placeholder, is an authored value and is kept.
    """
    mass = link.find("inertial/mass")
    if mass is None:
        return None
    raw = mass.get("value")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value <= 0.0:
        return None
    return value


def _parse_diagonal_inertia(value: Any) -> tuple[float, float, float]:
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    parts = [float(part) for part in parsed]
    if len(parts) != 3:
        raise ValueError(f"physics:diagonalInertia must have 3 components, got {value!r}")
    return (parts[0], parts[1], parts[2])


def _vendor_rigid_bodies(dynamics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    bodies: dict[str, dict[str, Any]] = {}
    for data in dynamics.values():
        if not isinstance(data, dict):
            continue
        for name, attrs in (data.get("rigid_bodies") or {}).items():
            bodies[str(name)] = dict(attrs or {})
    return bodies


def query_frame_mass_overrides(
    links: Iterable[ET.Element], dynamics: Mapping[str, Any]
) -> dict[str, tuple[float, tuple[float, float, float]]]:
    """Mass and diagonal inertia to author on query frames after URDF import.

    Vendor `physics:mass` + `physics:diagonalInertia` win, including the 1e-7 kg
    values shipped with in-repo hands. A query frame with neither a vendor pair
    nor a positive URDF mass gets the same 1e-7 kg placeholder. Links that
    already carry mass, and links that are not query frames, are omitted so
    their imported mass stays as authored.
    """
    vendor = _vendor_rigid_bodies(dynamics)
    overrides: dict[str, tuple[float, tuple[float, float, float]]] = {}

    def vendor_pair(name: str) -> tuple[float, tuple[float, float, float]] | None:
        attrs = vendor.get(name) or {}
        if "physics:mass" not in attrs or "physics:diagonalInertia" not in attrs:
            return None
        return float(attrs["physics:mass"]), _parse_diagonal_inertia(attrs["physics:diagonalInertia"])

    seen: set[str] = set()
    for link in links:
        name = link.get("name") or ""
        if not name.endswith(QUERY_FRAME_SUFFIXES):
            continue
        seen.add(name)
        pair = vendor_pair(name)
        if pair is not None:
            overrides[name] = pair
        elif link_inertial_mass(link) is None:
            overrides[name] = (QUERY_FRAME_PLACEHOLDER_MASS_KG, QUERY_FRAME_PLACEHOLDER_INERTIA)
    for name in vendor:
        if name in seen or not name.endswith(QUERY_FRAME_SUFFIXES):
            continue
        pair = vendor_pair(name)
        if pair is not None:
            overrides[name] = pair
    return overrides


def apply_query_frame_masses(prim: Any, overrides: Mapping[str, tuple[float, tuple[float, float, float]]]) -> None:
    """Write query-frame mass onto link prims, replacing the importer's 1 kg default."""
    from pxr import Gf, UsdPhysics

    for name, (mass_kg, inertia) in overrides.items():
        body = prim.GetChild(name)
        if not body or (hasattr(body, "IsValid") and not body.IsValid()):
            raise ValueError(f"Missing query frame: {name}")
        mass = UsdPhysics.MassAPI.Apply(body)
        # Create*Attr(default) does not overwrite a value the importer already authored.
        mass.CreateMassAttr().Set(float(mass_kg))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(part) for part in inertia)))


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


def _ensure_material(
    prim_path: str,
    key: str,
    *,
    materials_cfg: Mapping[str, Any],
    cache: dict[str, str],
) -> str:
    path = cache.get(key)
    if path is None:
        material_cfg = materials_cfg[key]
        path = f"{prim_path}/Looks/{key}"
        material_cfg.func(path, material_cfg)
        cache[key] = path
    return path


def _match_visual_prim(vis_elem: ET.Element, targets: list[Any], used: set[Any], fallback_idx: int) -> Any:
    vis_name = vis_elem.get("name") or ""
    mesh_el = vis_elem.find("geometry/mesh")
    stem = Path(mesh_el.get("filename")).stem if mesh_el is not None and mesh_el.get("filename") else ""
    target = next(
        (
            t
            for t in targets
            if t.GetPath() not in used
            and (
                (vis_name and (t.GetName() == vis_name or vis_name in str(t.GetPath())))
                or (stem and stem in str(t.GetPath()))
            )
        ),
        None,
    )
    if target is None or target.GetPath() in used:
        target = next((t for t in targets if t.GetPath() not in used), targets[fallback_idx])
    used.add(target.GetPath())
    return target


def bind_g1d_body_material(
    prim_path: str,
    visuals: Any,
    link_name: str,
    *,
    materials_cfg: Mapping[str, Any],
    link_materials: Mapping[str, str],
    cache: dict[str, str],
    sim_utils_mod: Any,
    urdf_link: ET.Element | None = None,
) -> bool:
    """Bind standard G1-D PBR finishes for `link_name`, honoring per-`<visual>` baked `g1d_*` URDF materials."""
    from env.robot_manager.robot_config._g1d_bake import urdf_visual_finish

    default_key = next((mat for pattern, mat in link_materials.items() if re.fullmatch(pattern, link_name)), None)

    if urdf_link is not None:
        vis_elems = urdf_link.findall("visual")
        if len(vis_elems) > 1:
            vis_finishes = [urdf_visual_finish(v) for v in vis_elems]
            if any(f in materials_cfg for f in vis_finishes if f is not None):
                from pxr import Usd, UsdGeom

                visuals.SetInstanceable(False)
                meshes = [p for p in Usd.PrimRange(visuals) if p.IsA(UsdGeom.Mesh)]
                targets = meshes if len(meshes) == len(vis_elems) else list(visuals.GetChildren())
                if len(targets) == len(vis_elems):
                    used: set[Any] = set()
                    bound_any = False
                    for idx, (vis_elem, finish) in enumerate(zip(vis_elems, vis_finishes)):
                        key = finish if (finish is not None and finish in materials_cfg) else default_key
                        if key is None or key not in materials_cfg:
                            continue
                        target = _match_visual_prim(vis_elem, targets, used, idx)
                        if hasattr(target, "SetInstanceable"):
                            target.SetInstanceable(False)
                        path = _ensure_material(prim_path, key, materials_cfg=materials_cfg, cache=cache)
                        sim_utils_mod.bind_visual_material(str(target.GetPath()), path)
                        bound_any = True
                    if bound_any:
                        return True
        elif len(vis_elems) == 1:
            single_finish = urdf_visual_finish(vis_elems[0])
            if single_finish is not None and single_finish in materials_cfg:
                default_key = single_finish

    if default_key is None or default_key not in materials_cfg:
        return False
    path = _ensure_material(prim_path, default_key, materials_cfg=materials_cfg, cache=cache)
    visuals.SetInstanceable(False)
    sim_utils_mod.bind_visual_material(str(visuals.GetPath()), path)
    return True
