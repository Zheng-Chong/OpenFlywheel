"""Manufacturer hand dynamics on the existing complete G1-D articulation."""

import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files import from_files
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

from env.global_configs import ROBOTS_PATH
from env.robot_manager.robot_config._g1d_common import (
    apply_filtered_pairs,
    apply_urdf_arm_limits,
    bind_g1d_body_material,
    dexhand_usd_dir,
    strip_dex1_gripper,
)
from env.robot_manager.robot_config._wuji_knit_glove import attach_wuji_knit_glove
from env.robot_manager.robot_config.g1d import (
    LINK_MATERIALS,
    MATERIALS,
    add_black_trim,
    get_robot_config as base_config,
)


@sim_utils.clone
def spawn(prim_path, cfg, *args, **kwargs):
    prim = from_files.spawn_from_urdf.__wrapped__(prim_path, cfg, *args, **kwargs)
    directory = Path(cfg.asset_path).parent
    contract = json.loads((directory / "model_contract.json").read_text())
    dyn_path = directory / "vendor_dynamics.json"
    dynamics = json.loads(dyn_path.read_text()) if dyn_path.is_file() else {}
    stage = prim.GetStage()
    # STL carries no appearance; URDF import ignores some inline colours.
    # Restore the existing G1-D finish and manufacturer hand RGB explicitly.
    source = ET.parse(cfg.asset_path).getroot()
    hand_links = {name for data in dynamics.values() for name in (data.get("rigid_bodies") or {})}
    materials = {}

    model_name = contract.get("model", "")
    is_sharpa_se = model_name == "g1d_sharpa_wave_w01_se"

    def _bind_hand_color(target_prim, color_elem, *, glossy_metal=False, link_name="", vis_name=""):
        rgb = tuple(float(v) for v in color_elem.get("rgba").split()[:3])
        emissive = None
        if glossy_metal:
            finish_tag = "_glossy"
            diffuse = (0.78, 0.80, 0.84)
            metallic = 0.96
            roughness = 0.08
        elif is_sharpa_se:
            is_elastomer = link_name.endswith("_elastomer")
            if vis_name == "visual_led_cyan":
                finish_tag = "_se_led_cyan"
                diffuse = (0.04, 0.76, 1.0)
                emissive = (0.12, 2.2, 3.2)
                metallic = 0.0
                roughness = 0.15
            elif vis_name == "visual_led_green":
                finish_tag = "_se_led_green"
                diffuse = (0.08, 0.96, 0.24)
                emissive = (0.15, 2.8, 0.35)
                metallic = 0.0
                roughness = 0.15
            elif vis_name == "visual_led_blue":
                finish_tag = "_se_led_blue"
                diffuse = (0.10, 0.42, 1.0)
                emissive = (0.20, 0.9, 3.2)
                metallic = 0.0
                roughness = 0.15
            elif vis_name == "visual_silver_joint" or min(rgb) > 0.5:
                finish_tag = "_se_silver_joint"
                diffuse = (0.68, 0.70, 0.73)
                metallic = 0.92
                roughness = 0.22
            else:
                finish_tag = "_se_elastomer" if is_elastomer else "_se_matte"
                diffuse = rgb
                metallic = 0.0 if is_elastomer else 0.18
                roughness = 0.92 if is_elastomer else 0.50
        else:
            finish_tag = ""
            diffuse = rgb
            metallic = 0.65 if min(rgb) > 0.5 else 0.0
            roughness = 0.55
        key = (
            "hand_"
            + str(tuple(round(v, 3) for v in rgb))
            .replace(" ", "")
            .replace(".", "_")
            .replace(",", "_")
            .replace("(", "")
            .replace(")", "")
            + finish_tag
        )
        path = prim_path + "/Looks/" + key
        if key not in materials:
            mat_kwargs = {
                "diffuse_color": diffuse,
                "metallic": metallic,
                "roughness": roughness,
            }
            if emissive is not None:
                mat_kwargs["emissive_color"] = emissive
            material_cfg = sim_utils.PreviewSurfaceCfg(**mat_kwargs)
            material_cfg.func(path, material_cfg)
            materials[key] = path
        target_prim.SetInstanceable(False)
        sim_utils.bind_visual_material(str(target_prim.GetPath()), materials[key])

    for link in source.findall("link"):
        name = link.get("name")
        link_prim = prim.GetChild(name)
        visuals = link_prim.GetChild("visuals") if link_prim else None
        if not visuals:
            continue
        if name in hand_links:
            vis_elems = link.findall("visual")
            if len(vis_elems) > 1:
                visuals.SetInstanceable(False)
                # Traverse Mesh prims after de-instancing; USD hides children of instanceable prims.
                meshes = [p for p in Usd.PrimRange(visuals) if p.IsA(UsdGeom.Mesh)]
                targets = meshes if len(meshes) == len(vis_elems) else list(visuals.GetChildren())
                if len(targets) == len(vis_elems):
                    used = set()
                    for idx, vis_elem in enumerate(vis_elems):
                        color = vis_elem.find("material/color")
                        if color is None:
                            continue
                        vis_name = vis_elem.get("name") or ""
                        mesh_el = vis_elem.find("geometry/mesh")
                        stem = Path(mesh_el.get("filename")).stem if mesh_el is not None else ""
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
                            target = next((t for t in targets if t.GetPath() not in used), targets[idx])
                        used.add(target.GetPath())
                        glossy = vis_name.startswith("visual_nail_") or "nail_cap" in stem
                        _bind_hand_color(target, color, glossy_metal=glossy, link_name=name, vis_name=vis_name)
                    continue
            color = link.find("visual/material/color")
            if color is None:
                continue
            _bind_hand_color(visuals, color, link_name=name)
            continue
        if name.endswith("_wuji_bridge_flange"):
            key = "wuji_bridge_flange_white"
            path = prim_path + "/Looks/" + key
            if key not in materials:
                material_cfg = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.93, 0.93, 0.91),
                    metallic=0.0,
                    roughness=0.55,
                )
                material_cfg.func(path, material_cfg)
                materials[key] = path
            visuals.SetInstanceable(False)
            sim_utils.bind_visual_material(str(visuals.GetPath()), materials[key])
            continue
        bind_g1d_body_material(
            prim_path,
            visuals,
            name,
            materials_cfg=MATERIALS,
            link_materials=LINK_MATERIALS,
            cache=materials,
            sim_utils_mod=sim_utils,
        )
    add_black_trim(prim)
    apply_filtered_pairs(prim, contract["collision_exclusions"], label="collision")
    for data in dynamics.values():
        # Preserve vendor USD numerical masses for geometry-free query frames.
        # Otherwise URDF import can assign its 1 kg fallback to a massless tip.
        for name, attrs in (data.get("rigid_bodies") or {}).items():
            if not attrs or not name.endswith(("_tip", "_fingertip", "_wrist_imu_frame")):
                continue
            if "physics:mass" not in attrs or "physics:diagonalInertia" not in attrs:
                continue
            body = prim.GetChild(name)
            if not body:
                raise ValueError(f"Missing query frame: {name}")
            mass = UsdPhysics.MassAPI.Apply(body)
            mass.CreateMassAttr(float(attrs["physics:mass"]))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*ast.literal_eval(attrs["physics:diagonalInertia"])))
        for name, attrs in (data.get("joints") or {}).items():
            if not attrs:
                continue  # Source standalone world fixation is absent on the mounted hand.
            joint = stage.GetPrimAtPath(prim_path + "/joints/" + name)
            if not joint:
                raise ValueError(f"Missing manufacturer joint: {name}")
            PhysxSchema.PhysxJointAPI.Apply(joint)
            for key, value in attrs.items():
                # Limits come from the original URDF; default drive targets
                # come from the explicit startup pose, not a saved GUI pose.
                if not key.startswith(("drive:", "physxJoint:")) or key.endswith(("targetPosition", "targetVelocity")):
                    continue
                attr = joint.GetAttribute(key)
                if not attr:
                    attr = joint.CreateAttribute(
                        key, Sdf.ValueTypeNames.Token if isinstance(value, str) else Sdf.ValueTypeNames.Float
                    )
                attr.Set(value)
    attach_wuji_knit_glove(prim, directory)
    return prim


def get_config(model, directory=None):
    directory = Path(directory) if directory is not None else (Path(ROBOTS_PATH) / model)
    contract = json.loads((directory / "model_contract.json").read_text())
    spec_path = directory / "runtime_spec.json"
    runtime_spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    dyn_path = directory / "vendor_dynamics.json"
    dynamics = json.loads(dyn_path.read_text()) if dyn_path.is_file() else {}
    config = base_config(mobile=True)
    config.spawn.func = spawn
    config.spawn.asset_path = str(directory / "robot.urdf")
    config.spawn.usd_dir = dexhand_usd_dir(directory, model)
    config.spawn.collider_type = "convex_hull"
    config.spawn.rigid_props.disable_gravity = False
    source = ET.parse(directory / "robot.urdf").getroot()
    # Preserve G1-D control gains, while respecting each URDF arm motor's
    # individual torque/velocity limit (in particular the wrist limits).
    apply_urdf_arm_limits(config, source)
    strip_dex1_gripper(config)
    for hand in contract["hands"].values():
        config.init_state.joint_pos.update({j: 0.0 for j in hand["joints"]})
    act_spec = runtime_spec.get("actuator") if isinstance(runtime_spec.get("actuator"), dict) else {}
    act_type = str(act_spec.get("type") or ("ideal_pd" if "sharpa" in model else "implicit")).lower()
    actuator = IdealPDActuatorCfg if act_type == "ideal_pd" else ImplicitActuatorCfg
    has_vendor_drives = any(
        any(bool(attrs) for attrs in (data.get("joints") or {}).values()) for data in dynamics.values()
    )
    stiffness = None if has_vendor_drives else act_spec.get("stiffness", 10.0)
    damping = None if has_vendor_drives else act_spec.get("damping", 0.5)
    hand_joints = [j for h in contract["hands"].values() for j in h["joints"]]
    if hand_joints:
        hand_limits = {j: values for hand in contract["hands"].values() for j, values in hand["limits"].items()}
        config.actuators["dexhand"] = actuator(
            joint_names_expr=hand_joints,
            stiffness=stiffness,
            damping=damping,
            effort_limit=None,
            # Manufacturer USD is a display/hold preset (Wuji: 2 Nm throughout).
            # URDF contains the per-motor nominal limits; preserve its safer caps.
            effort_limit_sim={j: v["effort"] for j, v in hand_limits.items()},
            velocity_limit=None,
            velocity_limit_sim={j: v["velocity"] for j, v in hand_limits.items()},
        )
    return config
