"""Pure-CPU tests for closed_loop_primitives.py (PyRUA-Dex stage primitives & AGAIN runner)."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.dexhands import (
    closed_loop_primitives as clp,
    cpu_geometry as cg,
    hand_registry as hr,
    tactile_bridge_unified as tbu,
)


def test_pure_cpu_import_hygiene():
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import scripts.dexhands.closed_loop_primitives as clp; "
        "assert clp.check_no_banned_sim_imports(), 'Banned simulator modules loaded'"
    )
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_canonical_codes_and_outcome_validation():
    assert len(clp.CANONICAL_ERROR_CODES) == 12
    assert clp.RECOVERABLE_ERROR_CODES | clp.TERMINAL_ERROR_CODES | {"E_OK"} == set(clp.CANONICAL_ERROR_CODES)
    assert not (clp.RECOVERABLE_ERROR_CODES & clp.TERMINAL_ERROR_CODES)

    ok_out = clp.PrimitiveOutcome(ok=True, stage="pre_shape", code="E_OK", steps_used=2)
    assert ok_out.to_dict()["code"] == "E_OK"
    assert clp.PrimitiveOutcome.from_dict(ok_out.to_dict()) == ok_out

    with pytest.raises(ValueError, match="Unknown canonical error code"):
        clp.PrimitiveOutcome(ok=False, stage="approach", code="E_BOGUS")

    with pytest.raises(ValueError, match="Inconsistent PrimitiveOutcome"):
        clp.PrimitiveOutcome(ok=True, stage="approach", code="E_NO_CONTACT")

    with pytest.raises(ValueError, match="Inconsistent PrimitiveOutcome"):
        clp.PrimitiveOutcome(ok=False, stage="approach", code="E_OK")


@pytest.mark.parametrize("hand_name", ["sharpa_wave", "wuji_hand2_2", "wuji_hand2_1", "inspire_rh56dftp"])
def test_multihand_context_and_custom_spec(hand_name: str):
    ctx = clp.ClosedLoopHandContext.create(hand_name, side="left", step_budget=100)
    assert ctx.spec.name == hand_name
    assert ctx.steps_left() == 100
    assert ctx.consume_steps(10) is True
    assert ctx.steps_left() == 90

    out = clp.pre_shape(ctx, ctx.rig.finger_targets(0.0), steps=1)
    assert out.ok is True
    assert out.code == "E_OK"
    assert ctx.steps_left() == 89

    # Custom registered DexHandSpec sharing existing URDF/contract via replace()
    custom_spec = replace(
        hr.INSPIRE_RH56DFTP_SPEC,
        name=f"custom_{hand_name}_test",
        aliases=(),
    )
    hr.register_dexhand_spec(custom_spec)
    try:
        custom_ctx = clp.ClosedLoopHandContext.create(custom_spec.name, side="right", step_budget=20)
        c_out = clp.pre_shape(custom_ctx, custom_ctx.rig.finger_targets(0.0))
        assert c_out.ok is True
    finally:
        hr.DEXHAND_REGISTRY.pop(custom_spec.name, None)


def _opposing_snapshot(hand_name: str = "sharpa_wave", source: str = "native_contact") -> tbu.UnifiedTactileSnapshot:
    bridge = tbu.TactileContactBridge(hand_name, side="left")
    if source == "tacmap":
        depths = {
            "thumb": np.full((4, 4), 0.002),
            "index": np.full((4, 4), 0.002),
        }
        link_poses = {
            bridge.spec.contact_link_map("left")["thumb"]: np.eye(4),
            bridge.spec.contact_link_map("left")["index"]: np.eye(4),
        }
        # Set opposing positions and normals directly via ContactObservation for deterministic geometry
        obs = [
            tbu.ContactObservation(
                finger="thumb",
                link_name=bridge.spec.contact_link_map("left")["thumb"],
                side="left",
                source="tacmap",
                unit="m",
                metric_depth_m=0.002,
                position_w=np.array([-0.02, 0.0, 0.1]),
                normal_w=np.array([1.0, 0.0, 0.0]),
                in_contact=True,
            ),
            tbu.ContactObservation(
                finger="index",
                link_name=bridge.spec.contact_link_map("left")["index"],
                side="left",
                source="tacmap",
                unit="m",
                metric_depth_m=0.002,
                position_w=np.array([0.02, 0.0, 0.1]),
                normal_w=np.array([-1.0, 0.0, 0.0]),
                in_contact=True,
            ),
        ]
        _ = (depths, link_poses)
        return bridge.fuse(obs)

    obs = [
        tbu.ContactObservation(
            finger="thumb",
            link_name=bridge.spec.contact_link_map("left")["thumb"],
            side="left",
            source=source,
            unit="N",
            normal_force_N=5.0,
            position_w=np.array([-0.02, 0.0, 0.1]),
            normal_w=np.array([1.0, 0.0, 0.0]),
            in_contact=True,
        ),
        tbu.ContactObservation(
            finger="index",
            link_name=bridge.spec.contact_link_map("left")["index"],
            side="left",
            source=source,
            unit="N",
            normal_force_N=5.0,
            position_w=np.array([0.02, 0.0, 0.1]),
            normal_w=np.array([-1.0, 0.0, 0.0]),
            in_contact=True,
        ),
    ]
    return bridge.fuse(obs)


def test_evaluate_holding_tactile_lag_and_failure_modes():
    com = np.array([0.0, 0.0, 0.1])

    # 1. Valid opposing native contact + TacMap contact
    ctx = clp.ClosedLoopHandContext.create("sharpa_wave", side="left")
    snap_ok = _opposing_snapshot("sharpa_wave", "native_contact")
    res_ok = clp.evaluate_holding(ctx, snap_ok, com=com, mass=0.25, q1_min=0.01)
    assert res_ok.ok is True
    assert res_ok.code == "E_OK"
    assert ctx.held is True
    assert res_ok.metrics["q1"] > 0.01

    ctx_tac = clp.ClosedLoopHandContext.create("sharpa_wave", side="left")
    res_tac = clp.evaluate_holding(ctx_tac, _opposing_snapshot("sharpa_wave", "tacmap"), com=com)
    assert res_tac.ok is True
    assert res_tac.metrics["max_metric_depth_m"] == pytest.approx(0.002)

    # 2. Empty-air closure -> E_NO_CONTACT
    ctx_empty = clp.ClosedLoopHandContext.create("wuji_hand2_2", side="left")
    q_empty = ctx_empty.rig.finger_targets(0.95)
    res_empty = clp.evaluate_holding(
        ctx_empty,
        q_cmd=q_empty,
        q_meas=q_empty,
        q_empty_closed=q_empty,
        com=com,
    )
    assert res_empty.ok is False
    assert res_empty.code == "E_NO_CONTACT"

    # 3. Calibrated joint lag on thumb + index with opposing geometry -> E_OK
    ctx_lag = clp.ClosedLoopHandContext.create("wuji_hand2_2", side="left")
    q_cmd = ctx_lag.rig.finger_targets(0.8)
    q_meas = dict(q_cmd)
    for j in ctx_lag.rig.flexion_joints("thumb") + ctx_lag.rig.flexion_joints("index"):
        q_meas[j] = q_cmd[j] - 0.15
    # Verify lag without com using geometry-free opposing normals or with com at midpoint
    tf = ctx_lag.rig.link_transforms(q_meas)
    pads = {f: tf[lk][:3, 3] for f, lk in ctx_lag.rig.pad_links.items()}
    mid_com = 0.5 * (pads["thumb"] + pads["index"])
    lag_obs = ctx_lag.tactile_bridge.from_joint_lag(
        np.array([q_cmd[j] for j in ctx_lag.rig.joints]),
        np.array([q_meas[j] for j in ctx_lag.rig.joints]),
        ctx_lag.rig.joints,
        link_poses=tf,
    )
    # Check single-finger lag gives E_LOW_OPPOSITION
    one_side_snap = ctx_lag.tactile_bridge.fuse([o for o in lag_obs if o.finger == "index"])
    res_one = clp.evaluate_holding(ctx_lag, one_side_snap, com=mid_com)
    assert res_one.ok is False
    assert res_one.code == "E_LOW_OPPOSITION"

    # 4. Same-side two fingers (no thumb) -> E_LOW_OPPOSITION
    same_side = ctx.tactile_bridge.fuse(
        [
            tbu.ContactObservation(
                finger="index",
                link_name="left_index_elastomer",
                side="left",
                source="native_contact",
                unit="N",
                normal_force_N=3.0,
                position_w=np.array([0.02, 0.0, 0.1]),
                normal_w=np.array([-1.0, 0.0, 0.0]),
                in_contact=True,
            ),
            tbu.ContactObservation(
                finger="middle",
                link_name="left_middle_elastomer",
                side="left",
                source="native_contact",
                unit="N",
                normal_force_N=3.0,
                position_w=np.array([0.02, 0.02, 0.1]),
                normal_w=np.array([-1.0, 0.0, 0.0]),
                in_contact=True,
            ),
        ]
    )
    res_same = clp.evaluate_holding(ctx, same_side, com=com, require_thumb=True)
    assert res_same.ok is False
    assert res_same.code == "E_LOW_OPPOSITION"

    # 5. Post-hold contact loss -> E_SLIP_OR_DROP
    ctx.held = True
    empty_snap = ctx.tactile_bridge.fuse([])
    res_drop = clp.evaluate_holding(ctx, empty_snap, com=com)
    assert res_drop.ok is False
    assert res_drop.code == "E_SLIP_OR_DROP"
    assert ctx.held is False


def test_all_nine_stage_primitives_and_zero_step_preconditions():
    ctx = clp.ClosedLoopHandContext.create("sharpa_wave", side="left", step_budget=50)
    q_open = ctx.rig.finger_targets(0.0)
    pads = ctx.rig.pad_positions(q_open)
    # pre_shape collision vs clear
    palm_hull = ctx.rig.hull_geoms()["left_hand_C_MC"]
    tf_open = ctx.rig.link_transforms(q_open)
    T_obj_bad = np.eye(4)
    T_obj_bad[:3, 3] = tf_open["left_hand_C_MC"][:3, :3] @ palm_hull.center + tf_open["left_hand_C_MC"][:3, 3]
    assert clp.pre_shape(ctx, q_open, obj_geoms=(cg.SphereGeom(radius=0.03), T_obj_bad)).code == "E_PREGRASP_COLLISION"
    T_obj_far = np.eye(4)
    T_obj_far[:3, 3] = np.array([0.5, 0.5, 0.5])
    assert clp.pre_shape(ctx, q_open, obj_geoms=(cg.SphereGeom(radius=0.02), T_obj_far)).code == "E_OK"

    # approach: IK unreachable, wrist collision, finger miss, ok
    assert clp.approach(ctx, ik_pos_err_m=0.02).code == "E_IK_UNREACHABLE"

    class _FakePreview:
        def __init__(self, clear: bool, diagnosis: str) -> None:
            self.clear = clear
            self.diagnosis = diagnosis
            self.palm_error_m = 0.03
            self.colliding_links = ["left_index_MP"]

    assert clp.approach(ctx, preview_result=_FakePreview(False, "adjust_wrist")).code == "E_PREGRASP_COLLISION"
    assert clp.approach(ctx, preview_result=_FakePreview(False, "adjust_fingers")).code == "E_FINGERTIP_MISS"
    assert clp.approach(ctx).code == "E_OK"

    # descend: early collision, topple, ok
    assert clp.descend(ctx, onset_early_collision=True).code == "E_ONSET_EARLY_COLLISION"
    assert clp.descend(ctx, obj_tilt_deg=30.0).code == "E_OBJECT_TOPPLED"
    assert clp.descend(ctx).code == "E_OK"

    # Zero-step precondition fast-fails BEFORE close_contact holds
    steps_before = ctx.steps_used
    vh_fail = clp.verify_hold(ctx)
    assert vh_fail.code == "E_NO_CONTACT" and vh_fail.steps_used == 0
    lift_fail = clp.lift(ctx, 0.10)
    assert lift_fail.code == "E_NO_CONTACT" and lift_fail.steps_used == 0
    place_fail = clp.place_release(ctx)
    assert place_fail.code == "E_NO_CONTACT" and place_fail.steps_used == 0
    assert ctx.steps_used == steps_before

    # close_contact -> verify_hold -> lift -> place_release nominal chain
    snap = _opposing_snapshot("sharpa_wave", "native_contact")
    com = np.array([0.0, 0.0, 0.1])
    assert clp.close_contact(ctx, snapshot=snap, com=com).code == "E_OK"
    assert clp.verify_hold(ctx, snapshot=snap, com=com).code == "E_OK"
    assert clp.lift(ctx, 0.10, obj_dropped=True).code == "E_SLIP_OR_DROP"
    ctx.held = True
    assert clp.lift(ctx, 0.10, snapshot=snap, com=com).code == "E_OK"
    assert clp.place_release(ctx, tilt_deg=18.0).code == "E_PLACE_TILT"
    ctx.held = True
    assert clp.place_release(ctx, xy_err_m=0.03).code == "E_FINGERTIP_MISS"
    ctx.held = True
    assert clp.place_release(ctx, xy_err_m=0.005, z_err_m=0.002, tilt_deg=2.0).code == "E_OK"

    # hook_insert & arc_pull precondition + failures
    bad_hook = clp.hook_insert(ctx, insert_depth_m=0.002, min_depth_m=0.01)
    assert bad_hook.code == "E_INCOMPLETE_HOOK"
    ctx.record(bad_hook)
    arc_fast_fail = clp.arc_pull(ctx, arc_progress=0.95)
    assert arc_fast_fail.code == "E_INCOMPLETE_HOOK" and arc_fast_fail.steps_used == 0
    ok_hook = clp.hook_insert(ctx, insert_depth_m=0.02, min_depth_m=0.01)
    assert ok_hook.code == "E_OK"
    ctx.record(ok_hook)
    assert clp.arc_pull(ctx, hand_gap_m=0.09).code == "E_SLIP_OR_DROP"
    assert clp.arc_pull(ctx, arc_progress=0.5).code == "E_INCOMPLETE_HOOK"
    assert clp.arc_pull(ctx, arc_progress=0.95).code == "E_OK"
    _ = pads


def test_stage_runner_again_recovery_zero_step_guard_and_budget():
    # 1. AGAIN pass-1 fails close_contact -> repair_hook fixes pass-2 -> succeeds
    attempt = {"n": 0}

    def st_pre(ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        return clp.pre_shape(ctx, ctx.rig.finger_targets(0.0), steps=1)

    def st_close(ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        attempt["n"] += 1
        if "close_contact" not in ctx.again:
            return clp.close_contact(
                ctx,
                snapshot=ctx.tactile_bridge.fuse([]),
                com=np.array([0.0, 0.0, 0.1]),
                steps=2,
            )
        return clp.close_contact(
            ctx,
            snapshot=_opposing_snapshot("sharpa_wave"),
            com=np.array([0.0, 0.0, 0.1]),
            steps=2,
        )

    def st_lift(ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        return clp.lift(ctx, 0.10, steps=2)

    repairs: list[str] = []
    runner = clp.StageRunner(
        [("pre_shape", st_pre), ("close_contact", st_close), ("lift", st_lift)],
        step_budget=30,
        max_passes=3,
        again=True,
        repair_hook=lambda out, _ctx: repairs.append(f"{out.stage}:{out.code}"),
    )
    summary = runner.run(spec_or_name="sharpa_wave")
    assert summary.ok is True
    assert summary.passes_used == 2
    assert summary.retries == 1
    assert attempt["n"] == 2
    # In pass 1, close_contact failed and broke the pass immediately (lift did not run in pass 1);
    # pass 2 resumed from close_contact onward and ran close_contact & lift.
    assert repairs == ["close_contact:E_NO_CONTACT"]
    assert summary.terminal_code == "E_OK"

    # 2. Zero-step no-progress guard prevents infinite loop even with max_passes=10
    calls = {"c": 0}

    def zero_step_fail(_ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        calls["c"] += 1
        return clp.PrimitiveOutcome(ok=False, stage="verify_hold", code="E_NO_CONTACT", steps_used=0)

    zero_runner = clp.StageRunner([("verify_hold", zero_step_fail)], step_budget=50, max_passes=10, again=True)
    zero_summary = zero_runner.run()
    assert zero_summary.ok is False
    assert calls["c"] == 1
    assert zero_summary.passes_used == 1

    # 3. Budget exhaustion produces E_TIMEOUT
    tight_runner = clp.StageRunner(
        [("pre_shape", lambda c: clp.pre_shape(c, steps=3)), ("approach", lambda c: clp.approach(c, steps=3))],
        step_budget=4,
        max_passes=3,
    )
    tight_summary = tight_runner.run()
    assert tight_summary.ok is False
    assert tight_summary.terminal_code == "E_TIMEOUT"
    assert tight_summary.budget_left == 0


@pytest.mark.parametrize("hand_name", ["sharpa_wave", "wuji_hand2_2", "wuji_hand2_1", "inspire_rh56dftp"])
def test_evaluate_holding_empty_air_closure_with_joint_lag_fails_closed(hand_name: str):
    ctx = clp.ClosedLoopHandContext.create(hand_name, side="left")
    q_empty = ctx.rig.normalize_qpos(ctx.spec.tripod_pinch_closed_q)
    q_cmd = dict(q_empty)
    for j in ctx.rig.flexion_joints("thumb") + ctx.rig.flexion_joints("index"):
        lo, hi = ctx.rig.finger_range[j]
        q_cmd[j] = float(np.clip(q_empty[j] + 0.25, min(lo, hi), max(lo, hi)))
    pads = ctx.rig.pad_positions(q_empty)
    com = 0.5 * (pads["thumb"] + pads["index"])

    res = clp.evaluate_holding(ctx, q_cmd=q_cmd, q_meas=q_empty, q_empty_closed=q_empty, com=com)
    assert res.ok is False
    assert res.code == "E_NO_CONTACT"

    ctx.held = True
    res_held = clp.evaluate_holding(ctx, q_cmd=q_cmd, q_meas=q_empty, q_empty_closed=q_empty, com=com)
    assert res_held.ok is False
    assert res_held.code == "E_SLIP_OR_DROP"


def test_stage_runner_breaks_on_failure_and_resets_history_across_runs():
    order: list[str] = []
    fail_once = {"done": False}

    def st_pre(ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        order.append("pre_shape")
        return clp.pre_shape(ctx, steps=1)

    def st_app(ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        order.append("approach")
        if not fail_once["done"]:
            fail_once["done"] = True
            return clp.approach(ctx, ik_pos_err_m=0.05, steps=1)
        return clp.approach(ctx, steps=1)

    def st_desc(ctx: clp.ClosedLoopHandContext) -> clp.PrimitiveOutcome:
        order.append("descend")
        return clp.descend(ctx, steps=1)

    runner = clp.StageRunner(
        [("pre_shape", st_pre), ("approach", st_app), ("descend", st_desc)],
        step_budget=30,
        max_passes=3,
        again=True,
    )
    s1 = runner.run(spec_or_name="sharpa_wave")
    assert s1.ok is True
    assert order == ["pre_shape", "approach", "approach", "descend"]
    assert len(runner.history) == len(s1.history) == 4

    # Second run on the same StageRunner resets runner.history & runner.last_outcomes cleanly
    order.clear()
    s2 = runner.run(spec_or_name="sharpa_wave")
    assert s2.ok is True
    assert order == ["pre_shape", "approach", "descend"]
    assert len(s2.history) == 3
    assert len(runner.history) == 3
    assert set(runner.last_outcomes) == {"pre_shape", "approach", "descend"}


def test_nonfinite_inputs_and_pre_shape_malformed_or_missing_stl(tmp_path: Path):
    import json

    ctx = clp.ClosedLoopHandContext.create("sharpa_wave", side="left", step_budget=200)
    q_open = ctx.rig.finger_targets(0.0)
    q_nan = dict(q_open)
    q_nan[ctx.rig.joints[0]] = float("nan")
    T_nan = np.eye(4)
    T_nan[0, 3] = float("nan")

    # All 9 primitives + evaluate_holding must fail closed on NaN/Inf
    assert clp.pre_shape(ctx, q_nan).code == "E_PREGRASP_COLLISION"
    assert clp.pre_shape(ctx, q_open, T_wrist=T_nan).code == "E_PREGRASP_COLLISION"
    assert clp.pre_shape(ctx, q_open, obj_geoms=(cg.BoxGeom(half_extents=(0.02, 0.02, 0.02)), np.eye(3))).code == (
        "E_PREGRASP_COLLISION"
    )
    assert clp.approach(ctx, ik_pos_err_m=float("nan")).code == "E_IK_UNREACHABLE"
    assert clp.descend(ctx, obj_tilt_deg=float("nan")).code == "E_OBJECT_TOPPLED"
    assert clp.descend(ctx, ik_err_m=float("inf")).code == "E_IK_UNREACHABLE"
    assert clp.close_contact(ctx, obj_tilt_deg=float("nan")).code == "E_OBJECT_TOPPLED"
    assert clp.evaluate_holding(ctx, q_cmd=q_nan, q_meas=q_open).code == "E_NO_CONTACT"

    ctx.held = True
    assert clp.verify_hold(ctx, obj_tilt_deg=float("nan")).code == "E_OBJECT_TOPPLED"
    ctx.held = True
    assert clp.lift(ctx, lift_dz_m=float("nan")).code == "E_SLIP_OR_DROP"
    ctx.held = True
    assert clp.lift(ctx, obj_tilt_deg=float("inf")).code == "E_OBJECT_TOPPLED"
    ctx.held = True
    assert clp.lift(ctx, ik_err_m=float("nan")).code == "E_IK_UNREACHABLE"
    assert clp.hook_insert(ctx, insert_depth_m=float("nan")).code == "E_INCOMPLETE_HOOK"
    ctx.last_outcomes.pop("hook_insert", None)
    assert clp.arc_pull(ctx, arc_progress=float("nan")).code == "E_INCOMPLETE_HOOK"
    assert clp.arc_pull(ctx, hand_gap_m=float("inf")).code == "E_SLIP_OR_DROP"
    ctx.held = True
    assert clp.place_release(ctx, tilt_deg=float("nan")).code == "E_PLACE_TILT"
    ctx.held = True
    assert clp.place_release(ctx, xy_err_m=float("nan")).code == "E_FINGERTIP_MISS"

    # Missing/LFS STL in pre_shape falls back to capsule kinematics preview (catches real collisions)
    robot_dir = tmp_path / "missing_stl_hand"
    meshes_dir = robot_dir / "meshes"
    meshes_dir.mkdir(parents=True)
    (meshes_dir / "palm.stl").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 100\n")
    src_contract = json.loads(hr.INSPIRE_RH56DFTP_SPEC.contract_path.read_text(encoding="utf-8"))
    (robot_dir / "model_contract.json").write_text(json.dumps(src_contract), encoding="utf-8")
    (robot_dir / "robot.urdf").write_text(
        """<robot name="missing_stl_hand">
  <link name="base_link"/>
  <link name="left_inspire_base_link">
    <collision><geometry><mesh filename="meshes/palm.stl"/></geometry></collision>
  </link>
  <link name="right_inspire_base_link"/>
  <joint name="b2l" type="fixed"><parent link="base_link"/><child link="left_inspire_base_link"/></joint>
  <joint name="b2r" type="fixed"><parent link="base_link"/><child link="right_inspire_base_link"/></joint>
</robot>""",
        encoding="utf-8",
    )
    spec_lfs = replace(
        hr.INSPIRE_RH56DFTP_SPEC,
        name="custom_lfs_preshape_test",
        robot_model="missing_stl_hand",
        robot_dir_override=robot_dir,
        aliases=(),
    )
    hr.register_dexhand_spec(spec_lfs)
    try:
        lfs_ctx = clp.ClosedLoopHandContext.create(spec_lfs, side="left", step_budget=20)
        # Palm capsule overlaps around (0, 0.11, 0)
        T_hit = np.eye(4)
        T_hit[:3, 3] = np.array([-0.015, 0.110, 0.0])
        res_hit = clp.pre_shape(lfs_ctx, obj_geoms=(cg.SphereGeom(radius=0.04), T_hit))
        assert res_hit.ok is False
        assert res_hit.code == "E_PREGRASP_COLLISION"
        assert res_hit.metrics.get("used_capsule_fallback") is True

        T_clear = np.eye(4)
        T_clear[:3, 3] = np.array([0.8, 0.8, 0.8])
        res_clear = clp.pre_shape(lfs_ctx, obj_geoms=(cg.SphereGeom(radius=0.02), T_clear))
        assert res_clear.ok is True
        assert res_clear.metrics.get("used_capsule_fallback") is True
    finally:
        hr.DEXHAND_REGISTRY.pop(spec_lfs.name, None)
