"""Unit tests for Wuji Hand 2.1 (Glove) skill vocab, non-grasp primitives, 11-relation sampler, and handover pool."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.g1d import wuji_primitives as wp, wuji_skill_vocab as vocab


def test_ego_v3_vocab_counts_and_synonym_merges():
    assert len(vocab.ROBOT_V1_SKILLS) == 17
    assert len(vocab.ROBOT_V2_SKILLS) == 7
    assert len(vocab.EGO_V3_EXTRA_SKILLS) == 9
    assert len(vocab.EGO_V3_SKILLS) == 33
    assert len(vocab.P0_WUJI_SKILLS) == 12
    assert set(vocab.P0_WUJI_SKILLS).issubset(vocab.EGO_V3_SKILLS)
    assert len(vocab.RELATIONS) == 11

    # Verify all synonym merges resolve into EGO_V3_SKILLS
    for raw, merged in vocab.SYNONYM_MERGES.items():
        assert vocab.normalize_skill(raw) == merged
        assert merged in vocab.EGO_V3_SKILLS

    with pytest.raises(ValueError):
        vocab.normalize_skill("nonexistent_skill_xyz")


def test_canonical_text_and_episode_validator_enforces_no_tactile_no_2d_aff():
    assert vocab.format_canonical_text("pick", "red mug") == "pick up the red mug"
    assert (
        vocab.format_canonical_text("place", "red mug", target="wooden tray", relation="left of")
        == "place the red mug left of the wooden tray"
    )
    assert vocab.format_canonical_text("insert", "apple", target="bowl") == "insert the apple into the bowl"
    assert vocab.format_canonical_text("press", "microwave start button") == "press the microwave start button"

    seg0 = vocab.build_skill_segment(
        0, "open", "microwave door", start_frame=0, end_frame=80, active_hand="right", primitive="hook_pull"
    )
    seg1 = vocab.build_skill_segment(
        1,
        "place",
        "red mug",
        target="tray",
        relation="next to",
        start_frame=81,
        end_frame=180,
        active_hand="left",
        primitive="power_cylindrical",
    )
    valid_meta = {
        "robot_model": vocab.ROBOT_MODEL_WUJI21_GLOVE,
        "tactile_enabled": False,
        "vocab_profile": vocab.VOCAB_PROFILE_EGO_V3,
        "aux_supervision": ["depth", "bbox_2d"],
        "skill_segments": [seg0, seg1],
    }
    assert vocab.validate_episode_skill_metadata(valid_meta) == []

    # Reject tactile_enabled=True
    bad_tactile = dict(valid_meta, tactile_enabled=True)
    assert any("tactile_enabled" in e for e in vocab.validate_episode_skill_metadata(bad_tactile))

    # Reject 2D affordance in aux_supervision
    bad_aux = dict(valid_meta, aux_supervision=["depth", "bbox_2d", "affordance_2d"])
    assert any("affordance" in e for e in vocab.validate_episode_skill_metadata(bad_aux))


@pytest.mark.parametrize("side", ("left", "right"))
def test_non_grasp_primitives_respect_glove_limits_and_safe_mcp_abd(side: str):
    lim = wp.glove_wuji_limits(side)
    assert lim.shape == (20, 2)

    poses = [
        wp.index_poke_qpos(side=side),
        wp.palm_push_qpos(side=side),
        *wp.hook_pull_qpos(side=side),
        *wp.pinch_twist_qpos(side=side, diameter_m=0.032),
    ]
    for q in poses:
        assert q.shape == (20,)
        assert np.all(q >= lim[:, 0] - 1e-9)
        assert np.all(q <= lim[:, 1] + 1e-9)
        for abd_idx in wp.MCP_ABD_INDICES:
            assert abs(float(q[abd_idx])) <= wp.MAX_SAFE_MCP_ABD + 1e-9

    # Index poke keeps index extended while middle/ring/pinky are curled > 1.0 rad
    q_poke = wp.index_poke_qpos(side=side)
    assert q_poke[4] < 0.2 and q_poke[6] < 0.2
    assert q_poke[8] > 1.0 and q_poke[12] > 1.0 and q_poke[16] > 1.0


def test_primitive_waypoint_planners_geometry_and_pivot():
    poke = wp.plan_index_poke_waypoints([0.1, -0.4, 0.75], surface_normal=[0.0, 0.0, 1.0], stroke_depth_m=0.02)
    assert np.isclose(np.linalg.det(poke.mount_rot.as_matrix()), 1.0, atol=1e-6)
    assert poke.hover_pos[2] > poke.approach_pos[2] > poke.contact_pos[2] > poke.action_end_pos[2]
    assert np.isclose(poke.contact_pos[2] - poke.action_end_pos[2], 0.02, atol=1e-6)

    push = wp.plan_palm_push_waypoints([0.0, -0.4, 0.76], push_dir=[1.0, 0.0, 0.0], push_dist_m=0.15)
    assert np.isclose(np.linalg.det(push.mount_rot.as_matrix()), 1.0, atol=1e-6)
    assert np.isclose(push.action_end_pos[0] - push.contact_pos[0], 0.15, atol=1e-6)

    pull = wp.plan_hook_pull_waypoints([0.0, -0.35, 0.78], pull_dir=[0.0, -1.0, 0.0], pull_dist_m=0.12)
    assert np.isclose(np.linalg.det(pull.mount_rot.as_matrix()), 1.0, atol=1e-6)
    assert np.isclose(pull.contact_pos[1] - pull.action_end_pos[1], 0.12, atol=1e-6)

    # Verify true Wuji URDF palm normal (-Y left / +Y right) and thumb (+X -> world +Z up) alignment
    for side, palm_local in (("left", [0.0, -1.0, 0.0]), ("right", [0.0, 1.0, 0.0])):
        for d in ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]):
            w_push = wp.plan_palm_push_waypoints([0.0, -0.4, 0.76], push_dir=d, side=side)
            assert np.allclose(w_push.mount_rot.apply(palm_local), d, atol=1e-6)
            assert np.allclose(w_push.mount_rot.apply([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6)
            w_pull = wp.plan_hook_pull_waypoints([0.0, -0.35, 0.78], pull_dir=d, side=side)
            assert np.allclose(w_pull.mount_rot.apply(palm_local), d, atol=1e-6)
            assert np.allclose(w_pull.mount_rot.apply([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6)

    knob = np.array([0.12, -0.38, 0.78], dtype=np.float64)
    twist = wp.plan_pinch_twist_waypoints(knob, rot_axis=[0.0, 0.0, 1.0], angle_rad=np.deg2rad(90.0), side="right")
    assert twist.action_end_rot is not None
    # Pinch center must remain pinned on knob center before and after 90 deg rotation
    off_r = wp._mirror_offset(wp.PINCH_CENTER_OFFSET_LEFT, "right")
    p_start = twist.contact_pos + twist.mount_rot.apply(off_r)
    p_end = twist.action_end_pos + twist.action_end_rot.apply(off_r)
    assert np.allclose(p_start, knob, atol=1e-6)
    assert np.allclose(p_end, knob, atol=1e-6)


def test_sample_relation_placement_all_11_relations():
    tc = [0.0, -0.40, 0.76]
    ts = [0.12, 0.10, 0.08]
    os_ = [0.05, 0.05, 0.06]
    rng = np.random.default_rng(42)
    pts = {r: wp.sample_relation_placement(tc, ts, os_, r, table_z=0.72, rng=rng) for r in vocab.RELATIONS}
    assert len(pts) == 11
    assert pts["left of"][0] < tc[0] - 0.08
    assert pts["right of"][0] > tc[0] + 0.08
    assert pts["in front of"][1] < tc[1] - 0.07
    assert pts["behind"][1] > tc[1] + 0.07
    assert pts["on"][2] > tc[2] + 0.05
    assert pts["in"][2] < pts["on"][2]


def test_verified_wuji_handover_pool_json():
    root = Path(__file__).resolve().parents[2]
    pool_path = root / "scripts" / "objects" / "wuji_handover_pool_saff95_verified.json"
    data = json.loads(pool_path.read_text(encoding="utf-8"))
    assert data["commercial_only"] is True
    assert data["stage2_verified_only"] is True
    objs = data["objects"]
    assert len(objs) >= 80
    for o in objs:
        assert max(o["size"][0], o["size"][1]) >= 0.10
        assert min(o["size"][0], o["size"][1]) <= 0.085
        assert float(o.get("mass", 0.0)) <= 0.45
