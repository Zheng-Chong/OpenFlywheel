"""Unified CPU tests for Affordance multi-hand experts, M1-M3 closed loop & A/B attribution."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import early_abort, stage_attribution  # noqa: E402
from scripts.datagen.plugins import (  # noqa: E402
    g1d_handover_anything_sharpa_wave as plug_ho_sw,
    g1d_handover_anything_wuji_hand2_1 as plug_ho_wj,
    g1d_pick_anything_sharpa_wave as plug_pick_sw,
    g1d_pick_anything_wuji_hand2_1 as plug_pick_wj,
    g1d_place_anything_sharpa_wave as plug_place_sw,
    g1d_place_anything_wuji_hand2_1 as plug_place_wj,
    g1d_put_anything_in_sharpa_wave as plug_put_sw,
    g1d_put_anything_in_wuji_hand2_1 as plug_put_wj,
)
from scripts.dexhands.closed_loop_primitives import PrimitiveOutcome  # noqa: E402
from scripts.dexhands.cpu_geometry import BoxGeom  # noqa: E402
from scripts.dexhands.hand_registry import get_dexhand_spec  # noqa: E402
from scripts.dexhands.spatial_constraints import RepairPolicy, apply_repair_params  # noqa: E402
from scripts.g1d import affordance_dexhand as dex_plan, affordance_wuji as wuji_plan  # noqa: E402
from scripts.objects import affordance_dexhand as dex_aff  # noqa: E402


def _make_mock_tactile_env(spec_name: str, active_force: float = 3.0):
    spec = get_dexhand_spec(spec_name)
    dof = int(spec.dof)
    robot = SimpleNamespace(
        type="target",
        config_key="left",
        robot_name=spec.robot_model,
        asset_name=spec.robot_model,
        arm_name="left_arm_joint_state",
        gripper_name="left_ee_joint_state",
    )

    contact_links = list(spec.contact_links("left"))
    link_poses = np.tile(np.array([0.0, -0.35, 0.78, 1.0, 0.0, 0.0, 0.0], dtype=np.float64), (len(contact_links), 1))

    def _get_tactile_contact(_rb, env_idx_list=None):
        if active_force <= 0.0:
            vecs = np.zeros((5, 3), dtype=np.float64)
        else:
            # Opposing thumb (+x) and index/middle (-x) contact forces
            vecs = np.array(
                [
                    [active_force, 0.0, 0.2],
                    [-active_force, 0.0, 0.2],
                    [-0.8 * active_force, 0.0, 0.2],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
        return {
            0: {
                "schema": "robodojo.native_normal_contact.v1",
                "link_names": contact_links,
                "normal_force_world_N": vecs,
                "link_pose_wxyz": link_poses,
            }
        }

    rm = SimpleNamespace(
        robot_list=[robot],
        get_tactile_contact=_get_tactile_contact,
        get_hand_state=lambda _rb, env_idx_list=None: {0: {"ee_joint_state": np.zeros(dof, dtype=np.float64)}},
    )
    lm = SimpleNamespace(
        get_instance_pose=lambda env_idx, label=None: (
            np.array([0.0, -0.35, 0.86], dtype=np.float64),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )
    )
    env = SimpleNamespace(
        robot_manager=rm,
        scene_manager=SimpleNamespace(layout_manager=lm),
    )
    return env, robot, spec


@pytest.mark.parametrize("hand_key", ["sharpa_wave", "wuji_hand2_2", "wuji_hand2_1"])
def test_closed_loop_coordinator_multihand_stages_and_tactile(hand_key):
    env, robot, spec = _make_mock_tactile_env(hand_key, active_force=3.2)
    info_out: dict = {}
    coord = dex_plan.DexHandClosedLoopCoordinator(env, spec, side="left", expert_mode="optimized", info_out=info_out)

    kin = dex_aff.get_dexhand_kinematics(spec)
    q_pre, q_tgt = dex_aff.tripod_pinch_qpos(0.04, kin)
    cand = dex_plan.PlannedDexGrasp(
        grasp_id="g_test_0",
        hand_side="left",
        ee_frame=spec.ee_frame("left"),
        grasp_type="tripod_pinch",
        position=np.array([0.0, -0.35, 0.78]),
        rotation=Rotation.identity(),
        wrist_position=np.array([-0.08, -0.35, 0.85]),
        wrist_rotation=Rotation.from_euler("y", math.radians(90.0)),
        approach_dir=np.array([0.0, 0.0, -1.0]),
        closing_axis=np.array([1.0, 0.0, 0.0]),
        thumb_dir=np.array([0.0, 1.0, 0.0]),
        width=0.04,
        preshape_qpos=q_pre,
        target_qpos=q_tgt,
        thumb_first_joints=0,
        thumb_lead_ratio=0.0,
        part_tag="body",
        score=0.85,
        base_score=0.85,
        verified=True,
        source="affordance_verified",
        execution_mode="pinch_bridge",
        name="test_cand",
        hand_type=spec.name,
    )
    ranked = coord.preview_and_refine_candidates(
        [cand],
        [0.0, -0.35, 0.77],
        [0.05, 0.05, 0.10],
        [1.0, 0.0, 0.0, 0.0],
        table_z=0.72,
    )
    assert len(ranked) == 1
    assert "kinematics_preview" in info_out

    q_open = np.zeros(spec.dof, dtype=np.float64)
    coord.record_pre_shape_and_approach(q_open, q_pre)
    T_obj = np.eye(4, dtype=np.float64)
    T_obj[:3, 3] = [0.0, -0.35, 0.77]
    obj_geoms = (BoxGeom(T=T_obj, half_extents=(0.025, 0.025, 0.05)),)
    wait = coord.check_onset_and_descend(
        cand.wrist_position,
        cand.wrist_rotation,
        cand.wrist_position,
        cand.wrist_rotation,
        q_pre,
        q_pre,
        obj_geoms,
        ik_err_m=0.002,
    )
    assert 0 <= wait <= 4
    assert "onset_decision" in info_out

    coord.close_and_verify(robot, q_tgt, require_thumb=True)
    coord.finish_lift(pre_lift_z=0.77, target_lift_m=0.08, ik_err_m=0.002)

    assert info_out["hand_name"] == spec.name
    assert info_out["expert_mode"] == "optimized"
    assert info_out["stage_attribution"]["ok"] is True
    assert info_out["stage_attribution"]["stages_ordered"] == [
        "pre_shape",
        "approach",
        "descend",
        "close_contact",
        "verify_hold",
        "lift",
    ]


def test_repair_policy_and_empty_air_clamping_guarantees():
    policy = RepairPolicy(max_attempts_per_stage=3, max_total_repairs=5)
    params = {"standoff_m": 0.005, "open_frac": 0.95}
    for code in ("E_ONSET_EARLY_COLLISION", "E_FINGERTIP_MISS", "E_NO_CONTACT", "E_PREGRASP_COLLISION"):
        action = policy.propose_repair(code, stage="close_contact", context_params=params)
        if not action.terminal_abort:
            params = apply_repair_params(params, action)
            assert params["standoff_m"] >= 0.0
            assert 0.0 <= params["open_frac"] <= 1.0

    # Empty-air closure fails closed via E_NO_CONTACT when q_empty_closed is supplied and no tactile contact occurs
    env_air, robot_air, spec_air = _make_mock_tactile_env("wuji_hand2_2", active_force=0.0)
    # Give a single-finger non-zero force so close_and_verify runs TactileContactBridge instead of stub fallback
    env_air.robot_manager.get_tactile_contact = lambda _rb, env_idx_list=None: {
        0: {
            "schema": "robodojo.native_normal_contact.v1",
            "link_names": list(spec_air.contact_links("left")),
            "normal_force_world_N": np.zeros((5, 3), dtype=np.float64),
        }
    }
    info_air: dict = {}
    coord_air = dex_plan.DexHandClosedLoopCoordinator(env_air, spec_air, side="left", info_out=info_air)
    q_cmd = np.full(spec_air.dof, 0.5, dtype=np.float64)
    env_air.robot_manager.get_hand_state = lambda _rb, env_idx_list=None: {0: {"ee_joint_state": q_cmd.copy()}}
    coord_air.close_and_verify(robot_air, q_cmd, q_empty_closed=q_cmd.copy(), require_thumb=True)
    assert coord_air.ctx.last_outcomes["close_contact"].ok is False
    assert coord_air.ctx.last_outcomes["close_contact"].code == "E_NO_CONTACT"


def test_stage_attribution_ab_baseline_vs_optimized_funnel():
    stages = ("pre_shape", "approach", "descend", "close_contact", "verify_hold", "lift")

    def _make_record(ep_id: str, ok: bool, fail_stage: str | None = None, code: str = "E_NO_CONTACT"):
        outcomes = []
        for st in stages:
            if fail_stage == st:
                outcomes.append(PrimitiveOutcome(ok=False, stage=st, code=code, steps_used=15).to_dict())
                break
            outcomes.append(PrimitiveOutcome(ok=True, stage=st, code="E_OK", steps_used=12).to_dict())
        return stage_attribution.episode_record_from_sidecar(
            {
                "episode_id": ep_id,
                "task": "g1d_pick_anything",
                "hand_name": "wuji_hand2_2",
                "accepted": ok,
                "frames": 180,
                "step_budget": 300,
                "stage_attribution": {
                    "stages_ordered": list(stages),
                    "outcomes": outcomes,
                },
            }
        )

    baseline_eps = [_make_record(f"b{i}", i == 0, None if i == 0 else "close_contact") for i in range(4)]
    optimized_eps = [_make_record(f"o{i}", True) for i in range(4)]

    funnel_b = stage_attribution.analyze_stage_funnel(baseline_eps)
    funnel_o = stage_attribution.analyze_stage_funnel(optimized_eps)
    diff = stage_attribution.compare_funnel_ab(funnel_b, funnel_o)

    assert funnel_b.bottleneck_stage == "close_contact"
    assert funnel_o.overall_sr > funnel_b.overall_sr
    assert diff["delta_sr"] == pytest.approx(0.75)
    assert "close_contact" in diff["per_stage_delta_r_k"]


def test_all_sharpa_and_wuji_plugins_wire_monitor_and_attribution(monkeypatch):
    plugins = [
        plug_pick_sw,
        plug_place_sw,
        plug_put_sw,
        plug_ho_sw,
        plug_pick_wj,
        plug_place_wj,
        plug_put_wj,
        plug_ho_wj,
    ]
    base_stub_env = SimpleNamespace(
        robot_manager=SimpleNamespace(
            robot_list=[
                SimpleNamespace(
                    type="target",
                    arm_name="left_arm_joint_state",
                    gripper_name="left_ee_joint_state",
                    gripper_name_orig="left_hand",
                )
            ]
        ),
        scene_manager=SimpleNamespace(
            layout_manager=SimpleNamespace(
                get_instance_pose=lambda idx, label=None: (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
            )
        ),
        entries=lambda idx: {"target": {}},
    )
    # Minimal __init__ stubs on upstream base Episode classes only (preserve dexhand plugin subclasses)
    plugin_mods = {p.__name__ for p in plugins}
    monkeypatch.setattr(plug_ho_wj, "wuji_hand_bodies", lambda _env: ([], ["left", "right"]))
    for p in plugins:
        for cls in p.Episode.__mro__[1:]:
            if cls.__name__ == "Episode" and cls.__module__ not in plugin_mods:
                monkeypatch.setattr(
                    cls,
                    "__init__",
                    lambda self, env: (
                        setattr(self, "env", env)
                        or setattr(self, "labels", ["target", "receptacle"])
                        or setattr(self, "meta", {"start": [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]})
                        or setattr(self, "history", {"object_poses": [np.zeros((2, 7))]})
                        or setattr(self, "last", True)
                        or setattr(self, "bodies", [])
                        or setattr(
                            self,
                            "tracker",
                            SimpleNamespace(update=lambda *a: None, wrong=False, clash=False, dropped=False),
                        )
                    ),
                )
                monkeypatch.setattr(cls, "summary", lambda self: {"final": True, **getattr(self, "meta", {})})

    monkeypatch.setattr(plug_ho_wj, "wuji_hand_bodies", lambda _env: ([], ["left", "right"]))
    for p in plugins:
        assert p is plug_pick_sw or p.__name__ in early_abort.DEXHAND_STAGE_PLUGINS, (
            f"{p.__name__} missing from DEXHAND_STAGE_PLUGINS"
        )
        ep = p.Episode(base_stub_env)
        assert hasattr(ep, "dexhand_stage_outcomes")
        assert hasattr(ep, "stage_runner")
        checker = early_abort.for_episode(p, ep)
        assert checker is not None
        assert hasattr(ep, "dexhand_stage_monitor")
        ep.dexhand_stage_outcomes.append(PrimitiveOutcome(ok=True, stage="pre_shape", code="E_OK", steps_used=1))
        assert checker(ep) is None
        summ = ep.summary()
        assert "stage_attribution" in summ
        assert summ["expert_mode"] == dex_plan.resolve_expert_mode()
        assert isinstance(wuji_plan._resolve_wuji_spec(None, hand="wuji_hand2_2").name, str)


def test_wuji_affordance_chosen_none_fallback_emits_stage_attribution(monkeypatch):
    from scripts.dexhands import pour_beans_sharpa as pbs, x_anything_sharpa as xas, x_anything_wuji as xaw
    from scripts.g1d import scripted_demo as sd

    spec = get_dexhand_spec("wuji_hand2_2")
    obj_pos = np.array([-0.15, -0.40, 0.84], dtype=np.float64)
    obj_ext = np.array([0.11, 0.11, 0.16], dtype=np.float64)  # > 0.074 m -> forces chosen is None
    arm_state = {"left_arm_joint_state": np.zeros(7), "right_arm_joint_state": np.zeros(7)}

    class MockArm:
        REACH = np.zeros(3, dtype=np.float64)
        rest = None

        def __init__(self, env, r, reach=None):
            self.robot = r
            self.arm_key = r.arm_name
            self.grip_key = r.gripper_name
            self.cols = list(range(7))
            self.REACH = np.zeros(3, dtype=np.float64) if reach is None else np.asarray(reach, dtype=np.float64)
            self.hand_limits = None
            self.key = SimpleNamespace(
                data=SimpleNamespace(soft_joint_pos_limits=np.array([[[-3.14, 3.14]] * 7], dtype=np.float64))
            )
            self._pos = np.array([-0.20 if self.arm_key.startswith("left") else 0.20, -0.35, 0.90], dtype=np.float64)
            self._rot = Rotation.identity()

        def q(self):
            return arm_state[self.arm_key].copy()

        def pose(self):
            return self._pos.copy(), self._rot

        def grasp_point(self):
            return self._pos + self._rot.apply(self.REACH)

        def ik(self, point, rot_t, smooth=False):
            self._rot = rot_t
            self._pos = np.asarray(point, dtype=np.float64) - self._rot.apply(self.REACH)
            return np.zeros(7, dtype=np.float64)

    monkeypatch.setattr(sd, "Arm", MockArm)
    monkeypatch.setattr(pbs, "HandArm", MockArm)
    monkeypatch.setattr(
        sd.Robot,
        "object",
        lambda _dummy, _lbl: (obj_pos.copy(), Rotation.identity(), obj_ext.copy(), 0.76, 0.3),
    )
    monkeypatch.setattr(
        xas,
        "_target_geometry",
        lambda _env: (obj_pos.copy(), Rotation.identity(), obj_ext.copy(), 0.76, 0.3),
    )
    monkeypatch.setattr(xaw, "_preposition_torso", lambda *a, **k: iter(()))

    def _make_stub_xaw(name: str):
        def _stub(env, *args, info_out=None, sess=None, **kwargs):
            if info_out is not None:
                info_out["grasp_source"] = "wuji_geometric"
                info_out["hand_side"] = "left"
            for i in range(5):
                if i == 3 and info_out is not None:
                    info_out["tactile_trigger"] = "opposing_contact"
                yield {
                    "left_arm_joint_state": [0.0] * 7,
                    "left_ee_joint_state": [0.2] * 20,
                    "right_arm_joint_state": [0.0] * 7,
                    "right_ee_joint_state": [0.0] * 20,
                    "waist_joint_state": [0.0, 0.0],
                    "lift_joint_state": [0.05],
                }

        return _stub

    monkeypatch.setattr(xaw, "wuji_pick_anything_actions", _make_stub_xaw("pick"))
    monkeypatch.setattr(xaw, "wuji_place_anything_actions", _make_stub_xaw("place"))
    monkeypatch.setattr(xaw, "wuji_handover_anything_actions", _make_stub_xaw("handover"))

    def _make_env():
        r_l = SimpleNamespace(
            type="target",
            config_key="left",
            robot_name=spec.robot_model,
            asset_name=spec.robot_model,
            arm_name="left_arm_joint_state",
            gripper_name="left_ee_joint_state",
            body_dims={"waist_joint_state": 2, "lift_joint_state": 1},
        )
        r_r = SimpleNamespace(
            type="target",
            config_key="right",
            robot_name=spec.robot_model,
            asset_name=spec.robot_model,
            arm_name="right_arm_joint_state",
            gripper_name="right_ee_joint_state",
        )
        contact_links = list(spec.contact_links("left"))
        link_poses = np.tile(np.array([0.0, -0.35, 0.84, 1.0, 0.0, 0.0, 0.0]), (len(contact_links), 1))
        rm = SimpleNamespace(
            robot_list=[r_l, r_r],
            process_name=lambda n: n,
            get_body_state=lambda r, env_idx_list=None: {
                0: {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.05]}
            },
            get_hand_state=lambda r, env_idx_list=None: {0: {"ee_joint_state": np.zeros(20)}},
            get_tactile_contact=lambda _rb, env_idx_list=None: {
                0: {
                    "schema": "robodojo.native_normal_contact.v1",
                    "link_names": contact_links,
                    "normal_force_world_N": np.array(
                        [[3.0, 0.0, 0.2], [-3.0, 0.0, 0.2], [-2.5, 0.0, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                    ),
                    "link_pose_wxyz": link_poses,
                }
            },
        )
        lm = SimpleNamespace(get_instance_pose=lambda idx, label=None: (obj_pos.copy(), np.array([1.0, 0.0, 0.0, 0.0])))
        return SimpleNamespace(
            robot_manager=rm,
            scene_manager=SimpleNamespace(layout_manager=lm),
            entries=lambda idx=0: {"target": {}},
        )

    for fn in (
        wuji_plan.pick_anything_wuji_affordance_actions,
        wuji_plan.place_anything_wuji_affordance_actions,
        wuji_plan.put_anything_in_wuji_affordance_actions,
        wuji_plan.handover_anything_wuji_affordance_actions,
    ):
        env_i = _make_env()
        info_i: dict = {}
        acts_i = list(fn(env_i, hand="wuji_hand2_2", info_out=info_i))
        assert len(acts_i) == 5
        assert info_i["grasp_source"] == "wuji_geometric"
        assert "stage_attribution" in info_i
        assert info_i["stage_attribution"]["ok"] is True
        assert hasattr(env_i, "_dexhand_stage_summary") and env_i._dexhand_stage_summary.ok is True
        assert info_i["stage_attribution"]["stages_ordered"] == [
            "pre_shape",
            "approach",
            "descend",
            "close_contact",
            "verify_hold",
            "lift",
        ]

    # Early generator close also emits stage_attribution and _dexhand_stage_summary
    env_e = _make_env()
    info_e: dict = {}
    gen_e = wuji_plan.pick_anything_wuji_affordance_actions(env_e, hand="wuji_hand2_2", info_out=info_e)
    next(gen_e)
    gen_e.close()
    assert "stage_attribution" in info_e
    assert hasattr(env_e, "_dexhand_stage_summary")
    assert info_e["stage_attribution"]["ok"] is False


def test_block_pattern_sharpa_shoulder_yaw_and_wuji_aligned_pinch(monkeypatch):
    import xml.etree.ElementTree as ET

    from scripts.dexhands import block_pattern_demo as bpd, hand_registry as hr
    from scripts.dexhands.kinematics import fk

    # 1. Sharpa optimized pinch sets shoulder_yaw_in=0.45 and PinchArm clamps inward yaw on both sides
    assert bpd._OPTIMIZED_SHARPA_PINCH.shoulder_yaw_in == pytest.approx(0.45)
    sharpa_spec = hr.SHARPA_WAVE_SPEC
    _, lo_s, hi_s = sharpa_spec.load_joint_limits("left")
    lim_s = np.column_stack([lo_s, hi_s])
    urdf_s = ET.parse(sharpa_spec.urdf_path).getroot()
    arm_names_l = [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]
    arm_names_r = [n.replace("left_", "right_") for n in arm_names_l]
    joint_names_s = arm_names_l + arm_names_r
    soft_lims_s = np.tile(np.array([[-3.0, 3.0]], dtype=np.float64), (len(joint_names_s), 1))
    soft_lims_s = soft_lims_s.reshape(1, len(joint_names_s), 2)
    monkeypatch.setattr(bpd, "NOMINAL_STARTS", 2)
    monkeypatch.setattr(bpd.sd.Arm, "__init__", lambda self, _e, _r: None)
    monkeypatch.setattr(bpd.sd.Arm, "pose", lambda self: (np.zeros(3), Rotation.identity()))
    for side, arm_names, cols, expect_idx, expect_val in (
        ("left", arm_names_l, list(range(7)), 0, -0.45),
        ("right", arm_names_r, list(range(7, 14)), 1, 0.45),
    ):
        robot_s = SimpleNamespace(
            robot_file=str(sharpa_spec.robot_dir),
            config_key=side,
            asset_name="g1d_sharpa_wave",
            ee_link_name=sharpa_spec.ee_frame(side),
            arm_name=f"{side}_arm_joint_state",
            gripper_name=f"{side}_ee_joint_state",
            hand_limits=lambda _lim=lim_s: _lim,
        )
        geo_s = bpd.geometry(robot_s, bpd._OPTIMIZED_SHARPA_PINCH)
        fake_key = SimpleNamespace(
            joint_names=joint_names_s,
            data=SimpleNamespace(
                joint_pos=np.zeros((1, len(joint_names_s)), dtype=np.float64),
                soft_joint_pos_limits=soft_lims_s,
                root_pos_w=np.zeros((1, 3), dtype=np.float64),
                root_quat_w=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            ),
        )
        monkeypatch.setattr(
            bpd.sd.Arm,
            "__init__",
            lambda self, _e, r, _fk=fake_key, _c=cols: (
                setattr(self, "robot", r)
                or setattr(self, "key", _fk)
                or setattr(self, "cols", _c)
                or setattr(self, "arm_key", r.arm_name)
                or setattr(self, "grip_key", r.gripper_name)
                or setattr(self, "origin", np.zeros(3, dtype=np.float64))
            ),
        )
        pa_inst = bpd.PinchArm(SimpleNamespace(), robot_s, geo_s, pinch=bpd._OPTIMIZED_SHARPA_PINCH)
        yaw_idx = arm_names.index(f"{side}_shoulder_yaw_joint")
        assert pa_inst.lim[yaw_idx, expect_idx] == pytest.approx(expect_val)

    # 2. _OPTIMIZED_WUJI_PINCH: aligned index/middle X (<=1.5 mm) & Z (<=3 mm), pad>=75mm, baseline WUJI untouched
    assert bpd.BASELINE_PINCHES["g1d_wuji_hand2_2"] is bpd.WUJI
    assert bpd.get_pinch_config("g1d_wuji_hand2_2", expert_mode="baseline") is bpd.WUJI
    wuji_spec = hr.WUJI_HAND2_2_SPEC
    joints_w, lo_w, hi_w = wuji_spec.load_joint_limits("left")
    lim_w = np.column_stack([lo_w, hi_w])
    urdf_w = ET.parse(wuji_spec.urdf_path).getroot()
    for name in ("g1d_wuji_hand2_2", "g1d_wuji_hand2_2_with_glove", "g1d_wuji_hand2_1", "g1d_wuji_hand2_1_with_glove"):
        p_opt = bpd.get_pinch_config(name, expert_mode="optimized")
        assert p_opt.pad == pytest.approx(0.008)
        assert p_opt.shoulder_yaw_in == pytest.approx(0.45)
        pad_m = bpd._compute_pinch_pad_metrics(wuji_spec, p_opt)
        assert pad_m["open_pad_clearance_m"] >= 0.075
    geo_w = bpd.geometry(
        SimpleNamespace(
            robot_file=str(wuji_spec.robot_dir),
            config_key="left",
            asset_name="g1d_wuji_hand2_2",
            hand_limits=lambda: lim_w,
        ),
        bpd._OPTIMIZED_WUJI_PINCH,
    )
    R_world = (bpd.sd.TOP_ROT * geo_w.frame.inv()).as_matrix()
    closed_w = np.asarray(bpd._OPTIMIZED_WUJI_PINCH.closed, dtype=np.float64)
    open_w = np.asarray(bpd._OPTIMIZED_WUJI_PINCH.open, dtype=np.float64)
    for g in np.linspace(0.45, 1.0, 12):
        tf = fk(urdf_w, dict(zip(joints_w, closed_w + g * (open_w - closed_w))))
        inv = np.linalg.inv(tf[bpd._OPTIMIZED_WUJI_PINCH.ee])
        th, ix, mi = [R_world @ (inv @ tf[lk] @ np.r_[off, 1.0])[:3] for lk, off in bpd._OPTIMIZED_WUJI_PINCH.tips]
        assert abs(ix[0] - mi[0]) <= 0.0015
        assert abs(ix[2] - th[2]) <= 0.0030
        assert abs(mi[2] - th[2]) <= 0.0030

    # 3. PinchRobot calibrator lag threshold (0.040 rad for Wuji, spec default for Sharpa) & thin-block squeeze
    class _FakeArm:
        def __init__(self, env, robot, geo, *, pinch=None):
            self.robot = robot
            self.geo = geo
            self.arm_key = robot.arm_name
            self.grip_key = robot.gripper_name

        def q(self):
            return np.zeros(7, dtype=np.float64)

        def grasp_point(self):
            return np.zeros(3, dtype=np.float64)

        def pose(self):
            return np.zeros(3, dtype=np.float64), Rotation.identity()

    monkeypatch.setattr(bpd, "PinchArm", _FakeArm)
    for model, spec_exp, expected_thresh in (
        ("g1d_wuji_hand2_2", wuji_spec, 0.040),
        ("g1d_sharpa_wave", sharpa_spec, sharpa_spec.default_lag_threshold_rad),
    ):
        _, lo_m, hi_m = spec_exp.load_joint_limits("left")
        lim_m = np.column_stack([lo_m, hi_m])
        rb_l = SimpleNamespace(
            type="target",
            asset_name=model,
            config_key="left",
            arm_name="left_arm",
            gripper_name="left_gripper",
            robot_file=str(spec_exp.robot_dir),
            hand_limits=lambda _l=lim_m: _l,
        )
        rb_r = SimpleNamespace(
            type="target",
            asset_name=model,
            config_key="right",
            arm_name="right_arm",
            gripper_name="right_gripper",
            robot_file=str(spec_exp.robot_dir),
            hand_limits=lambda _l=lim_m: _l,
        )
        env_pr = SimpleNamespace(
            robot_manager=SimpleNamespace(robot_list=[rb_l, rb_r], process_name=lambda n: n),
            scene_manager=SimpleNamespace(layout_manager=SimpleNamespace()),
        )
        pr = bpd.PinchRobot(env_pr, expert_mode="optimized")
        assert pr.closed_loop_contexts["left_arm"].tactile_bridge.calibrator.default_threshold_rad == pytest.approx(
            expected_thresh
        )
        if model == "g1d_wuji_hand2_2":
            g_std = pr.closing(bpd.WIDTH, block_height=0.030)
            g_thin = pr.closing(bpd.WIDTH, block_height=0.015)
            assert g_thin == pytest.approx(max(0.05, g_std - 0.04))
        assert urdf_s is not None
