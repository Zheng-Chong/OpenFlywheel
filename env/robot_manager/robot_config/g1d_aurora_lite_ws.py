"""CAD-derived Aurora Lite / WS variant; calibration remains explicitly pending."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files import from_files

from env.global_configs import ROBOTS_PATH
from env.robot_manager.robot_config._g1d_bake import is_baked_g1d_appearance
from env.robot_manager.robot_config._g1d_common import (
    apply_filtered_pairs,
    bind_g1d_body_material,
    strip_dex1_gripper,
)
from env.robot_manager.robot_config.g1d import (
    LINK_MATERIALS,
    MATERIALS,
    add_black_trim,
    get_robot_config as _g1d_config,
)


@sim_utils.clone
def _spawn_g1d_aurora(prim_path, cfg, *args, **kwargs):
    prim = from_files.spawn_from_urdf.__wrapped__(prim_path, cfg, *args, **kwargs)
    # Isaac's URDF import does not consistently retain inline STL colours.
    # Reuse the G1-D visual finish and give the new CAD groups explicit PBR
    # bindings. These visual estimates do not change collision/contact physics.
    colors = {
        **MATERIALS,
        "aurora_base": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.37, 0.40), metallic=0.7, roughness=0.5),
        "aurora_black": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.025, 0.03, 0.035), roughness=0.65),
        "aurora_gel": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.18, 0.23), roughness=0.65),
    }
    aurora_links = {
        r".*_aurora_.*_gel_link.*": "aurora_gel",
        r".*_aurora_.*base_link": "aurora_base",
        r".*_aurora_.*": "aurora_black",
        **LINK_MATERIALS,
    }
    source = ET.parse(cfg.asset_path).getroot()
    urdf_links = {el.get("name"): el for el in source.findall("link") if el.get("name")}
    materials: dict[str, str] = {}
    for link in prim.GetChildren():
        visuals = link.GetChild("visuals")
        if not visuals:
            continue
        lname = link.GetName()
        bind_g1d_body_material(
            prim_path,
            visuals,
            lname,
            materials_cfg=colors,
            link_materials=aurora_links,
            cache=materials,
            sim_utils_mod=sim_utils,
            urdf_link=urdf_links.get(lname),
        )
    if not is_baked_g1d_appearance(source):
        add_black_trim(prim)
    contract_path = Path(cfg.asset_path).parent / "physics_contract.json"
    contract = json.loads(contract_path.read_text())
    pairs = [(a, b) for a, others in contract["filtered_pairs"].items() for b in others]
    pairs += contract["additional_internal_slider_carrier_pairs"]
    apply_filtered_pairs(prim, pairs, label="Aurora collision-filter")
    return prim


def get_robot_config():
    config = _g1d_config(mobile=False)
    config.spawn.func = _spawn_g1d_aurora
    config.spawn.asset_path = f"{ROBOTS_PATH}/g1d_aurora_lite_ws/g1d_aurora_lite_ws.urdf"
    config.spawn.usd_dir = f"{ROBOTS_PATH}/g1d_aurora_lite_ws/usd"
    strip_dex1_gripper(config, pop_actuator=False)
    config.init_state.joint_pos[".*_aurora_.*_jaw_joint"] = 0.0425
    # Per-jaw limit from the product specification. Gains and contact response
    # are simulation estimates; this does not establish real force calibration.
    config.actuators["gripper"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_aurora_.*_jaw_joint"],
        effort_limit_sim=40.0,
        velocity_limit_sim=0.07,
        stiffness=1e4,
        damping=100.0,
    )
    return config
