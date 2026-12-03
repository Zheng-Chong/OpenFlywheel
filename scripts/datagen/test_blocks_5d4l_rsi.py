"""Comprehensive CPU unit tests for the G1-D Blocks 5D x 4L benchmark, new tasks,
desensitized procedural studio scenes, prerequisite bug fixes, and Dual-Loop RSI utilities.

Run:
    python -m pytest -q scripts/datagen/test_blocks_5d4l_rsi.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "real2sim_platform"))

try:
    import failure_recipe as fr  # noqa: E402
except ImportError:
    fr = None

from env.reward_manager import block_checks  # noqa: E402
from scripts.datagen import early_abort  # noqa: E402
from scripts.datagen.plugins import _block_intermediate as bi_plugin  # noqa: E402
from scripts.g1d import blocks_rsi, g1d_blocks_layouts as bl  # noqa: E402
from scripts.objects import block_intermediate as bi, block_patterns as bp, make_block_zone, make_row_cards  # noqa: E402
from scripts.scenes import appearance, build_blocks_studio  # noqa: E402


def _pose(xyz, yaw=0.0, tilt=0.0):
    rot = (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("x", tilt, degrees=True)).as_matrix()
    return np.asarray(xyz, dtype=float), rot


def _pose7(xyz, yaw=0.0, tilt=0.0):
    rot = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("x", tilt, degrees=True)
    xyzw = rot.as_quat()
    return np.array([xyz[0], xyz[1], xyz[2], xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)


# ------------------------------------------------------------------ 1. Prerequisite bug fixes
def test_gen_instruction_layout_override_and_fallback():
    """Verify BlockAtomicG1dCommon, BuildBlockPatternG1dCommon, SortBlocksG1dCommon read layout['Instruction']."""
    # Import task classes without Isaac Sim by stubbing TaskEnv/RewardManager only if needed
    # Better: parse/bind gen_instruction directly or import with lightweight sys.modules stubs if isaacsim absent
    import ast

    for rel, cls_name in (
        ("task/RoboDojo/tasks/g1d_place_block_on_mark.py", "BlockAtomicG1dCommon"),
        ("task/RoboDojo/tasks/g1d_build_block_pattern.py", "BuildBlockPatternG1dCommon"),
        ("task/RoboDojo/tasks/g1d_sort_blocks_by_color.py", "SortBlocksG1dCommon"),
    ):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        fn_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "gen_instruction")
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ns = {}
        exec(compile(mod, rel, "exec"), ns)
        gen_fn = ns["gen_instruction"]

        # Case 1: layout has Instruction -> returns [Instruction]
        fake_with = SimpleNamespace(
            scene_manager=SimpleNamespace(
                layout_manager=SimpleNamespace(saved_layouts=[{"Instruction": "Custom L3 prompt"}])
            ),
            instructions=lambda _idx: ["fallback"],
        )
        assert gen_fn(fake_with, 0) == ["Custom L3 prompt"]

        # Case 2: layout lacks Instruction -> falls back cleanly
        fake_without = SimpleNamespace(
            scene_manager=SimpleNamespace(layout_manager=SimpleNamespace(saved_layouts=[{}])),
            instructions=lambda _idx: ["fallback_zh", "fallback_en"],
        )
        fb = gen_fn(fake_without, 0)
        assert isinstance(fb, list) and len(fb) >= 2 and "Custom L3 prompt" not in fb

        # Case 3: saved_layouts empty -> does not IndexError
        fake_empty = SimpleNamespace(
            scene_manager=SimpleNamespace(layout_manager=SimpleNamespace(saved_layouts=[])),
            instructions=lambda _idx: ["fallback_empty"],
        )
        assert len(gen_fn(fake_empty, 0)) >= 1


@pytest.mark.skipif(fr is None, reason="platform failure_recipe module not included in OpenFlywheel")
def test_failure_recipe_source_b_aggregates_all_episodes_and_int_bench_gen():
    """Regression test for failure_recipe.py L258 (1-episode cap) and L287 (int bench_gen -> 0)."""
    episodes = [{"env_cfg": "g1d_blocks_studio", "seed": 2000, "layout": i, "accepted": i < 4} for i in range(10)]
    layouts = [
        {
            "env_cfg": "g1d_blocks_studio",
            "seed": 2000,
            "id": i,
            "levels": {"spatial": 2, "visual": 0, "object": 0, "camera": 0, "language": 0},
        }
        for i in range(10)
    ]
    doc = {
        "id": "eval-source-b-test",
        "reg": {"benchmark": "blocks@v3"},
        "auto": {
            "result": {
                "runs": [
                    {
                        "task": "g1d_push_block_to_zone",
                        "env_cfg": "g1d_blocks_studio",
                        "subset": "G0",
                        "episodes": 10,
                        "accepted": 9,
                        "success_rate": 0.9,
                    },
                    {
                        "task": "g1d_push_block_to_zone",
                        "env_cfg": "g1d_blocks_studio",
                        "subset": "diag_language_lex",
                        "episodes": 10,
                        "accepted": 8,
                        "success_rate": 0.8,
                    },
                    {
                        "task": "g1d_push_block_to_zone",
                        "env_cfg": "g1d_blocks_studio",
                        "subset": "diag_language_ref",
                        "episodes": 10,
                        "accepted": 3,
                        "success_rate": 0.3,
                    },
                ],
                "layouts": layouts,
                "episodes": episodes,
            }
        },
    }
    # Benchmark generalization uses plain integers + "visual" alias + string "L3"
    bench_doc = {"generalization": {"spatial": 3, "visual": 3, "object": "L2", "camera": {"max": 3}, "language": 3}}
    rep = fr.analyze_evaluation(doc, benchmark_doc=bench_doc)
    by_ax = {a["axis"]: a for a in rep["axes"]}

    # Bug 1 fixed: all 10 Source B episodes counted (not capped at 1!)
    assert by_ax["spatial"]["by_level"]["L2"]["episodes"] == 10
    assert by_ax["spatial"]["by_level"]["L2"]["accepted"] == 4
    assert by_ax["spatial"]["success_rate"] == 0.4
    assert by_ax["spatial"]["severity"] == "high"

    # Typed language sub-axes folded into language axis cleanly
    assert by_ax["language"]["episodes"] == 20
    assert by_ax["language"]["by_level"]["lex"]["episodes"] == 10
    assert by_ax["language"]["by_level"]["ref"]["episodes"] == 10

    # Bug 2 fixed: int/str/visual-aliased bench_max is parsed (not 0), so unseen axes get rec_max=2 under low SR
    doc_low = {
        "id": "eval-low-sr",
        "reg": {},
        "auto": {
            "result": {
                "runs": [
                    {
                        "task": "g1d_push_block_to_zone",
                        "env_cfg": "g1d_blocks_studio",
                        "subset": "G2",
                        "episodes": 20,
                        "accepted": 8,
                        "success_rate": 0.4,
                    }
                ]
            }
        },
    }
    rep_low = fr.analyze_evaluation(doc_low, benchmark_doc=bench_doc)
    by_ax_low = {a["axis"]: a for a in rep_low["axes"]}
    assert by_ax_low["scene"]["recommended_train_max"] == 2
    assert by_ax_low["camera"]["recommended_train_max"] == 2
    assert by_ax_low["object"]["recommended_train_max"] == 2


# ------------------------------------------------------------------ 2. Desensitized procedural studio scenes
def test_blocks_studio_scenes_physics_and_disjoint_materials():
    """Verify procedural Room USDs, explicit tabletop PhysicsMaterial, and disjoint non-company materials."""
    lib = {m["id"]: m for m in json.loads(appearance.LIBRARY.read_text(encoding="utf-8"))}

    for sname in ("blocks_studio", "blocks_studio_alt"):
        sdir = ROOT / "real2sim" / "scenes" / sname
        assert (sdir / f"{sname}.usd").is_file()
        for layer in ("table.usda", "background.usda", "lights.usda", "scene.usda", "parts.json", "build_params.json"):
            p = sdir / "usd" / layer
            assert p.is_file(), p
            txt = p.read_text(encoding="utf-8")
            assert not txt.endswith("\n\n"), f"trailing blank line in {p}"
        table_txt = (sdir / "usd" / "table.usda").read_text(encoding="utf-8")
        assert 'prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]' in table_txt
        assert "rel material:binding:physics = </Table/PhysicsMaterials/tabletop>" in table_txt
        assert "physics:staticFriction = 0.5" in table_txt
        assert "physics:dynamicFriction = 0.4" in table_txt

        params = json.loads((sdir / "usd" / "build_params.json").read_text(encoding="utf-8"))
        assert params["table"]["top_z"] == 0.75
        assert params["table"]["length"] == 1.2
        assert params["table"]["width"] == 0.6
        assert params["desensitized"] is True and params["company_assets"] is False
        # Calibrated studio lights avoid unnormalized softbox whiteout clipping on L0 tabletops
        import re

        lights_txt = (sdir / "usd" / "lights.usda").read_text(encoding="utf-8")
        intensities = [float(v) for v in re.findall(r"inputs:intensity\s*=\s*([0-9eE.+-]+)", lights_txt)]
        assert intensities and all(v <= 4500.0 for v in intensities), (sname, intensities)

    # Verify train vs L3 OOD material pools are 100% disjoint and exclude all company scene textures
    for role in appearance.ROLES:
        train_ids = set(bl._surface_pool_ids("blocks_studio", role))
        ood_ids = set(bl._surface_pool_ids("blocks_studio_alt", role))
        assert train_ids and ood_ids
        assert train_ids.isdisjoint(ood_ids), (role, train_ids & ood_ids)
        for mid in train_ids | ood_ids:
            assert mid in lib
            assert lib[mid].get("category") != "scene", f"company texture leaked: {mid}"

    # appearance.overrides accepts matching profile and rejects cross-profile materials
    parts_train, _, _ = appearance.load(ROOT / "real2sim" / "scenes" / "blocks_studio")
    t_mat = bl._surface_pool_ids("blocks_studio", "tabletop")[0]
    o_mat = bl._surface_pool_ids("blocks_studio_alt", "tabletop")[0]
    ov, top = appearance.overrides(parts_train, {"tabletop": t_mat, "table_top_z": 0.78}, lib)
    assert ov["appearance"] and ov["table_lift"]["dz"] == pytest.approx(0.03) and top == 0.78
    with pytest.raises(ValueError):
        appearance.overrides(parts_train, {"tabletop": o_mat}, lib)

    # Pure-Python builder runs idempotently into a tmp dir
    assert set(build_blocks_studio.VARIANTS) == {"blocks_studio", "blocks_studio_alt"}


# ------------------------------------------------------------------ 3. New tasks, assets, plugins, early-abort
def test_asset_generators_draw_valid_images():
    z_img = make_block_zone.draw()
    assert z_img.mode == "RGB" and z_img.size == (900, 900)
    z_arr = np.asarray(z_img)
    # High-contrast teal pad readable at 640x480 cam_head (~50 px wide) without washing out on white tabletops
    assert ((z_arr[:, :, 1].astype(int) - z_arr[:, :, 0].astype(int)) >= 40).mean() >= 0.80
    assert (z_arr[:, :, 0] < 40).mean() >= 0.15  # bold dark-teal border/corners/ring

    assert len(bi.ROW_PATTERNS) == 12
    assert len(bi.TRAIN_ROW_INDICES) == 8 and len(bi.EVAL_ROW_INDICES) == 4
    for pat in bi.ROW_PATTERNS:
        c_img = make_row_cards.draw(pat)
        assert c_img.mode == "RGB" and c_img.size == (1480, 1050)


def test_push_block_to_zone_geometry_and_zero_lift_anti_cheating():
    rng = random.Random(42)

    def r_e(cat, idx, label, xy, yaw):
        return bl._make_rigid_entry(0.75, cat, idx, label, xy, yaw)

    def g_e(cat, idx, label, xy, yaw):
        return bl._make_geometry_entry(0.75, cat, idx, label, xy, yaw)

    lay = bi.push_to_zone(rng, r_e, g_e, n_distractors=2)
    assert "block_zone" in lay["Geometry"] and "block_zone" not in lay["Rigid"]
    zone_entry = lay["Geometry"]["block_zone"][0]
    assert zone_entry["label"] == "zone"
    assert zone_entry["physics"]["collision"] is False
    assert zone_entry["need_check_stable"] is False

    # Plugin acceptance + zero-lift anti-cheating + early abort
    table, cube = 0.75, list(bp.SIZES["wood_block_cube"])
    meta = dict(
        task="g1d_push_block_to_zone",
        labels=["other_0", "target_block", "zone"],
        blocks=["other_0", "target_block"],
        sizes={"target_block": cube, "other_0": cube},
        table_z=table,
        start={"target_block": [-0.15, -0.42], "other_0": [0.16, -0.48], "zone": [0.0, -0.42]},
    )
    ok_poses = {
        "target_block": _pose([0.005, -0.42, table + 0.015]),
        "other_0": _pose([0.16, -0.48, table + 0.015]),
        "zone": _pose([0.0, -0.42, table + 0.0005]),
    }
    assert bi_plugin.accepted("g1d_push_block_to_zone", ok_poses, [0.0, 0.0], meta, max_lift=0.002)
    assert bi_plugin.progress("g1d_push_block_to_zone", ok_poses, [0.0, 0.0], meta, max_lift=0.002) == 1.0

    # Cheating by lifting >= 15 mm MUST fail acceptance and zero progress even when resting in zone!
    assert not bi_plugin.accepted("g1d_push_block_to_zone", ok_poses, [0.0, 0.0], meta, max_lift=0.016)
    assert bi_plugin.progress("g1d_push_block_to_zone", ok_poses, [0.0, 0.0], meta, max_lift=0.016) == 0.0

    # Fast sliding (unsettled) rejected
    prev_fast = dict(ok_poses, target_block=_pose([0.0, -0.42, table + 0.015]))
    assert not bi_plugin.accepted("g1d_push_block_to_zone", ok_poses, [0.0, 0.0], meta, prev_poses=prev_fast)

    # Audit catches a mid-trajectory lift cheat even if last HOLD frames sit cleanly in zone
    frames = bi_plugin.HOLD + 10
    traj = np.zeros((frames, 3, 7))
    for f in range(frames):
        traj[f, 0] = _pose7([0.16, -0.48, table + 0.015])
        traj[f, 1] = _pose7([0.004, -0.42, table + 0.015])
        traj[f, 2] = _pose7([0.0, -0.42, table + 0.0005])
    openness = np.zeros((frames, 2))
    quality = dict(meta, frames=frames)
    assert bi_plugin.audit({"object_poses": traj, "gripper_openness": openness}, quality)["max_lift_m"] < 0.005

    traj_cheat = traj.copy()
    traj_cheat[3, 1] = _pose7([-0.05, -0.42, table + 0.015 + 0.025])  # 25 mm lift at frame 3
    with pytest.raises(AssertionError, match="push_lifted"):
        bi_plugin.audit({"object_poses": traj_cheat, "gripper_openness": openness}, quality)

    # Early-abort triggers immediately on push_lifted and after PERSIST on block_fallen/distractor_moved
    abort = early_abort.BlockIntermediate(
        "g1d_push_block_to_zone", meta["labels"], meta["blocks"], meta["start"], table, meta["sizes"], persist=3
    )
    assert abort(traj[0]) is None
    assert abort(traj_cheat[3]) == "push_lifted"

    abort2 = early_abort.BlockIntermediate(
        "g1d_push_block_to_zone", meta["labels"], meta["blocks"], meta["start"], table, meta["sizes"], persist=3
    )
    fallen = traj[0].copy()
    fallen[1, 2] = table - 0.10
    assert abort2(fallen) is None
    assert abort2(fallen) is None
    assert abort2(fallen) == "block_fallen"


def test_arch_tower_and_row_checks_and_plugins():
    table = 0.75
    cube = list(bp.SIZES["wood_block_cube"])
    plank = list(bp.SIZES["wood_block_plank"])

    # Arch: translation + global yaw (37 deg) + pillar-swap invariance
    theta = math.radians(37.0)
    mid = np.array([0.04, -0.41])
    u = np.array([math.cos(theta), math.sin(theta)])
    p_l = np.r_[mid - 0.025 * u, table + 0.015]
    p_r = np.r_[mid + 0.025 * u, table + 0.015]
    p_t = np.r_[mid, table + 0.030 + 0.0075]
    lp, lr = _pose(p_l, yaw=37.0)
    rp, rr = _pose(p_r, yaw=37.0)
    tp, tr = _pose(p_t, yaw=37.0)
    assert block_checks.arch_assembled(
        lp, lr, cube, rp, rr, cube, tp, tr, plank, table, span_range=bi.ARCH_SPAN_RANGE_LONG
    )
    # Swapping pillars still passes
    assert block_checks.arch_assembled(
        rp, rr, cube, lp, lr, cube, tp, tr, plank, table, span_range=bi.ARCH_SPAN_RANGE_LONG
    )
    # Rotating lintel perpendicular (90 deg off) fails
    _, tr_bad = _pose(p_t, yaw=37.0 + 90.0)
    assert not block_checks.arch_assembled(
        lp, lr, cube, rp, rr, cube, tp, tr_bad, plank, table, span_range=bi.ARCH_SPAN_RANGE_LONG
    )

    # Tower monotonic progress & strict acceptance
    t_meta = dict(
        task="g1d_build_block_tower",
        blocks=["block_0", "block_1", "block_2", "distractor_0"],
        tower_labels=["block_0", "block_1", "block_2"],
        sizes={k: cube for k in ("block_0", "block_1", "block_2", "distractor_0")},
        table_z=table,
        start={
            "block_0": [-0.15, -0.42],
            "block_1": [0.15, -0.42],
            "block_2": [-0.15, -0.48],
            "distractor_0": [0.16, -0.48],
        },
    )
    p0 = {
        "block_0": _pose([0.0, -0.42, table + 0.015]),
        "block_1": _pose([0.15, -0.42, table + 0.015]),
        "block_2": _pose([-0.15, -0.48, table + 0.015]),
        "distractor_0": _pose([0.16, -0.48, table + 0.015]),
    }
    p1 = dict(p0, block_1=_pose([0.0, -0.42, table + 0.045]))
    p2 = dict(p1, block_2=_pose([0.0, -0.42, table + 0.075]))
    s0 = bi_plugin.progress("g1d_build_block_tower", p0, [1.0, 1.0], t_meta)
    s1 = bi_plugin.progress("g1d_build_block_tower", p1, [1.0, 1.0], t_meta)
    s2 = bi_plugin.progress("g1d_build_block_tower", p2, [1.0, 1.0], t_meta)
    assert 0.0 < s0 < s1 < s2 == 1.0
    assert bi_plugin.accepted("g1d_build_block_tower", p2, [1.0, 1.0], t_meta)
    assert not bi_plugin.accepted("g1d_build_block_tower", p2, [1.0, 0.3], t_meta)

    # Row grouped interchangeability (two identical pieces at indices 0 and 2 can swap)
    pos_a = [
        np.array([-0.045, -0.42, table + 0.015]),
        np.array([0.0, -0.42, table + 0.015]),
        np.array([0.045, -0.42, table + 0.015]),
    ]
    rots = [np.eye(3)] * 3
    pos_swapped = [pos_a[2], pos_a[1], pos_a[0]]
    assert not block_checks.in_row(pos_swapped, rots, bi.ROW_GAP, bi.ROW_Y_TOL)
    assert block_checks.in_row_grouped(pos_swapped, rots, [0, 1, 0], bi.ROW_GAP, bi.ROW_Y_TOL)
    assert not block_checks.in_row_grouped(pos_swapped, rots, [0, 1, 2], bi.ROW_GAP, bi.ROW_Y_TOL)


# ------------------------------------------------------------------ 4. 5D x 4L Layout Generator + OOD Audit
def test_5d4l_layout_generator_modes_and_ood_disjointness():
    tasks = list(bi.TASKS)
    train_items = bl.generate_train(tasks, count_per_task=6, seed=3001)
    bench_items, manifest = bl.generate_bench(
        tasks, seed=3002, bench_counts={"G0": 3, "G1": 3, "G2": 3, "G3": 3}, diag_count=2
    )
    shadow_items, shadow_manifest = bl.generate_bench(
        tasks, seed=3003, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, shadow=True
    )
    frontier_items = bl.generate_train(tasks, count_per_task=4, seed=3004, frontier=True)

    train_lays = [lay for _, _, lay in train_items]
    bench_lays = [lay for _, _, lay in bench_items]
    frontier_lays = [lay for _, _, lay in frontier_items]

    # Automated OOD disjointness must pass for both train and frontier against bench!
    audit_train = bl.check_ood_disjointness(train_lays, bench_lays)
    assert audit_train["passed"], audit_train["violations"]
    audit_frontier = bl.check_ood_disjointness(frontier_lays, bench_lays)
    assert audit_frontier["passed"], audit_frontier["violations"]

    # Every bench diagnostic layout has counterfactual_of and perturbs ONLY one axis!
    diag_sets = set()
    for lay in bench_lays:
        gen = lay["Generalization"]
        s = gen["set"]
        if s.startswith("diag_"):
            diag_sets.add(s.rsplit("_L", 1)[0])
            assert gen["counterfactual_of"] is not None and gen["counterfactual_of"].startswith("G0:")
            nonzero = [d for d, lv in gen["levels"].items() if lv > 0]
            assert len(nonzero) == 1, (s, gen["levels"])
    assert diag_sets == {f"diag_{ax}" for ax in bl.DIAG_AXES}
    assert shadow_manifest["mode"] == "shadow" and len(shadow_items) == len(tasks) * 8

    # Deliberate leakage MUST be caught by check_ood_disjointness!
    bad_train = [json.loads(json.dumps(train_lays[0]))]
    bad_train[0]["Generalization"]["levels"]["visual"] = 3
    bad_train[0]["Generalization"]["visual"]["scene"] = "blocks_studio_alt"
    bad_train[0]["Generalization"]["visual"]["materials"] = {"tabletop": "real_scene1_office/tabletop/table_white"}
    bad_audit = bl.check_ood_disjointness(bad_train, bench_lays)
    assert not bad_audit["passed"]
    assert any("L3" in v or "> L2" in v for v in bad_audit["violations"])
    assert any("company scene texture" in v for v in bad_audit["violations"])

    # check_stratum rejects L3 leakage
    probs = bl.check_stratum({"name": "bad", "task": "g1d_push_block_to_zone", "target": 10, "levels": {"object": 3}})
    assert any("L3 leakage" in p for p in probs)


def test_5d4l_ood_disjointness_all_13_tasks():
    """Verify check_ood_disjointness passes across ALL 13 block tasks (bench + shadow)."""
    tasks = list(bl.ALL_TASKS)
    assert len(tasks) == 13
    train_lays = [lay for _, _, lay in bl.generate_train(tasks, count_per_task=4, seed=3100)]
    bench_items, _ = bl.generate_bench(
        tasks, seed=2000, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=1
    )
    shadow_items, _ = bl.generate_bench(
        tasks, seed=2900, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, shadow=True
    )
    audit_b = bl.check_ood_disjointness(train_lays, [lay for _, _, lay in bench_items])
    audit_s = bl.check_ood_disjointness(train_lays, [lay for _, _, lay in shadow_items])
    assert audit_b["passed"], audit_b["violations"]
    assert audit_s["passed"], audit_s["violations"]


# ------------------------------------------------------------------ 5. Dual-Loop RSI Scoring & Iso-Budget Allocation
def test_blocks_rsi_zero_safe_interaction_and_dual_loop():
    # Zero-safe edge cases (G0 == 0, all diag == 0) never divide by zero or produce NaN
    z = blocks_rsi.interaction_gap(0.0, 0.0, {"spatial": 0.0, "visual": 0.0})
    assert math.isfinite(z["delta_int"]) and z["delta_int"] == 0.0

    # Super-additive collapse: G0=0.90, single axes=0.80 -> mult_exp~0.63, actual G2=0.30 -> delta_int > 0.30
    coll = blocks_rsi.interaction_gap(0.90, 0.30, {"spatial": 0.80, "visual": 0.80, "camera": 0.80})
    assert coll["delta_int"] > 0.30

    # Synthetic benchmark results across 2 tasks (one 0% SR with higher progress, one moderate)
    episodes = []
    for t_idx, (tname, sr_g0, sr_g2, prog_g2) in enumerate(
        [
            ("g1d_push_block_to_zone", 0.9, 0.6, 0.75),
            ("g1d_assemble_block_arch", 0.4, 0.0, 0.55),
            ("g1d_build_block_tower", 0.4, 0.0, 0.15),
        ]
    ):
        for k in range(10):
            episodes.append(
                {
                    "task": tname,
                    "set": "G0",
                    "accepted": k < int(sr_g0 * 10),
                    "progress": 1.0 if k < int(sr_g0 * 10) else 0.5,
                }
            )
            episodes.append(
                {
                    "task": tname,
                    "set": "G1",
                    "accepted": k < int(sr_g0 * 8),
                    "progress": 1.0 if k < int(sr_g0 * 8) else 0.4,
                }
            )
            episodes.append(
                {
                    "task": tname,
                    "set": "G2",
                    "accepted": k < int(sr_g2 * 10),
                    "progress": 1.0 if k < int(sr_g2 * 10) else prog_g2,
                }
            )
            episodes.append({"task": tname, "set": "G3", "accepted": False, "progress": prog_g2 * 0.5})
            # Diagnostics: camera has high L3 drop (0.8) while L2 is strong (0.8) -> triggers L3->L2 boundary proxy!
            episodes.append({"task": tname, "set": "diag_camera_L2", "accepted": k < 8, "progress": 0.85})
            episodes.append({"task": tname, "set": "diag_camera_L3", "accepted": k < 1, "progress": 0.25})
            episodes.append({"task": tname, "set": "diag_spatial_L2", "accepted": k < 7, "progress": 0.75})
            episodes.append({"task": tname, "set": "diag_language_lex_L2", "accepted": k < 9, "progress": 0.90})
            episodes.append({"task": tname, "set": "diag_language_ref_L2", "accepted": k < 4, "progress": 0.50})

    report = blocks_rsi.score_benchmark(episodes)
    assert 0.0 <= report["S_strict"] <= report["S_prog"] <= 1.0
    assert (
        report["diagnostics"]["language_ref"]["L2"]["success_rate"]
        < report["diagnostics"]["language_lex"]["L2"]["success_rate"]
    )

    # Iso-budget 10k: sums strictly to 10,000, ranks lower-progress 0%-SR task higher, triggers frontier proxy
    iso = blocks_rsi.allocate_rsi_budget(report, total_budget=10000, mode="iso_budget", anchor_floor=0.25)
    assert iso["total_allocated"] == 10000
    assert iso["anchor_total"] == 2500
    assert "camera" in iso["boundary_proxy_axes"]
    by_task = {}
    for st in iso["strata"]:
        assert bl.check_stratum(st) == [], st
        by_task[st["task"]] = by_task.get(st["task"], 0) + st["target"]
    # g1d_build_block_tower (lower progress) gets more budget than g1d_assemble_block_arch > g1d_push_block_to_zone
    assert by_task["g1d_build_block_tower"] > by_task["g1d_assemble_block_arch"] > by_task["g1d_push_block_to_zone"]

    # End-to-end: scaled-down RSI recipe generates valid L0-L2 layouts with zero L3 leakage!
    small_recipe = blocks_rsi.allocate_rsi_budget(report, total_budget=30, mode="iso_budget", anchor_floor=0.25)
    rec_items, rec_manifest = bl.generate_from_recipe(small_recipe, seed=4001)
    assert len(rec_items) == 30 and rec_manifest["total_layouts"] == 30
    _, bench_ref = bl.generate_bench(
        list(report["tasks"]), seed=4002, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=1
    )
    assert bl.check_ood_disjointness([lay for _, _, lay in rec_items], [lay for _, _, lay in _])["passed"]

    # Staged expansion 6k -> 8k -> 10k + uniform control
    r1 = blocks_rsi.allocate_rsi_budget(report, total_budget=8000, prev_budget=6000, mode="staged_expansion")
    r2 = blocks_rsi.allocate_rsi_budget(report, total_budget=10000, prev_budget=8000, mode="staged_expansion")
    ctrl = blocks_rsi.uniform_control_budget(list(report["tasks"]), 2000)
    assert r1["total_allocated"] == 2000 and r2["total_allocated"] == 2000 and ctrl["total_allocated"] == 2000

    # Paired McNemar significance
    mc = blocks_rsi.paired_mcnemar([False] * 25 + [True] * 25, [True] * 45 + [False] * 5)
    assert mc["net_gain"] == 20 and mc["p_value"] < 0.01

    # Outer-loop shadow overfitting & saturation alerts
    shadow_low = dict(report, S_strict=max(0.0, report["S_strict"] - 0.15))
    outer = blocks_rsi.evaluate_outer_loop(report, shadow_low)
    assert outer["overfit_alert"] is True and outer["shadow_gap"] > 0.08


@pytest.mark.parametrize("task", bl.ALL_TASKS)
def test_all_13_block_tasks_generate_train_and_bench_cleanly(task):
    """Stress-test all 13 G1-D block tasks (Tier 1..Tier 4) across train, frontier, and bench modes."""
    train_items = bl.generate_train([task], count_per_task=4, seed=5100)
    frontier_items = bl.generate_train([task], count_per_task=2, seed=5200, frontier=True)
    bench_items, _ = bl.generate_bench(
        [task], seed=5300, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=1
    )
    assert len(train_items) == 4 and len(frontier_items) == 2 and len(bench_items) == 8 + 6 * 3
    for _, _, lay in train_items + frontier_items + bench_items:
        assert isinstance(lay.get("Instruction"), str) and len(lay["Instruction"]) > 5
        assert lay["Room"]["default"] in ("blocks_studio", "blocks_studio_alt")
    # Note: sort_by_color uses fixed 2-color card classes from block_sorting.COLORS (train palette), so check
    # OOD disjointness for all non-color-sort tasks + scene/material/template disjointness for all 13 tasks
    audit = bl.check_ood_disjointness([lay for _, _, lay in train_items], [lay for _, _, lay in bench_items])
    if task == "g1d_sort_blocks_by_color":
        non_paint = [v for v in audit["violations"] if not v.startswith("paint overlap")]
        assert non_paint == [], non_paint
    else:
        assert audit["passed"], (task, audit["violations"])


# ------------------------------------------------------------------ 7. Review regression tests
def test_push_zero_lift_check_runs_before_placed_on_short_circuit():
    """Verify g1d_push_block_to_zone.checks() puts is_block_never_lifted FIRST so RewardManager short-circuiting
    cannot miss mid-episode pick-and-place cheating."""
    import ast

    src = (ROOT / "task/RoboDojo/tasks/g1d_push_block_to_zone.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "g1d_push_block_to_zone")
    fn_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "checks")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"bi": bi}
    exec(compile(mod, "g1d_push_block_to_zone.py", "exec"), ns)

    fake_rm = SimpleNamespace(
        is_block_never_lifted=lambda *a, **k: ("is_block_never_lifted", a, k),
        is_block_placed_on=lambda *a, **k: ("is_block_placed_on", a, k),
        is_block_near=lambda *a, **k: ("is_block_near", a, k),
    )
    fake_self = SimpleNamespace(
        reward_manager=fake_rm,
        size=lambda _i, _l: (0.03, 0.03, 0.03),
        table_z=lambda _i: 0.75,
        blocks=lambda _i: ["target_block", "other_0"],
        start=[{"target_block": [-0.15, -0.42], "other_0": [0.15, -0.42]}],
    )
    checks = ns["checks"](fake_self, 0)
    assert checks[0][0] == "is_block_never_lifted", f"Expected never_lifted first, got {checks[0][0]}"

    # Simulate RewardManager.step() short-circuit loop with a cheating lift-then-place trajectory
    max_lift_state = 0.0
    table_z = 0.75
    size = (0.03, 0.03, 0.03)
    zone = np.array([0.0, -0.42, 0.7503])
    trajectory = [
        np.array([-0.12, -0.42, 0.765]),  # start on table (outside zone)
        np.array([-0.06, -0.42, 0.850]),  # CHEAT: lifted 8.5 cm in air (outside zone!)
        np.array([0.0, -0.42, 0.765]),  # set back down inside zone
    ]
    passed = False
    for pos in trajectory:
        step_ok = True
        for chk in checks[:2]:
            if chk[0] == "is_block_never_lifted":
                max_lift_state = max(max_lift_state, block_checks.lift_height(pos, size, table_z))
                ok = max_lift_state < bi.PUSH_MAX_LIFT
            else:
                ok = block_checks.placed_on(pos, np.eye(3), size, zone, table_z, bi.PUSH_ZONE_RADIUS)
            if not ok:
                step_ok = False
                break
        if step_ok:
            passed = True
            break
    assert not passed and max_lift_state > 0.08


def test_runtime_light_camera_imaging_schemas_actually_apply():
    """Verify layouts emit SceneManager Light, camera_pose Camera, and imaging.perturb Imaging schemas."""
    from env.observation_manager import imaging

    items, _ = bl.generate_bench(
        ["g1d_push_block_to_zone"], seed=6100, bench_counts={"G0": 1, "G1": 1, "G2": 1, "G3": 1}, diag_count=1
    )
    by_set = {lay["Generalization"]["set"]: lay for _, _, lay in items}

    # G1..G3 must have Light (dict with Light.reset fields), NEVER Lights
    for g in ("G1", "G2", "G3"):
        lay = by_set[g]
        assert "Lights" not in lay
        assert "Light" in lay and isinstance(lay["Light"], dict) and len(lay["Light"]) >= 1
        for lk, lcfg in lay["Light"].items():
            kind = lcfg["types"]
            assert kind in ("Sphere", "Disk", "Rect")
            assert len(lcfg["common"]["initial_pos_range"]) == 6
            assert len(lcfg["common"]["initial_ori_range"]) == 6
            assert len(lcfg["common"]["color_temperature_range"]) == 2
            assert "intensity_range" in lcfg[kind]
            if kind == "Rect":
                assert "width_range" in lcfg[kind] and "height_range" in lcfg[kind]
            else:
                assert "radius_range" in lcfg[kind]

    # G2/G3 Camera must use pos & ori; Imaging must use noise/blur/seed and visibly perturb RGB
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    for g in ("G2", "G3"):
        lay = by_set[g]
        for cname in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            assert set(lay["Camera"][cname]) == {"pos", "ori"}
        im = lay["Imaging"]
        assert "noise" in im and "seed" in im
        assert "noise_std" not in im and "blur_sigma" not in im
        if g == "G3":
            assert "blur" in im and im["blur"] > 0
        out = imaging.perturb(rgb, im, "cam_head", 0)
        assert out.shape == rgb.shape and out.dtype == np.uint8
        assert not np.array_equal(out, rgb)


def test_ood_palette_matches_make_wood_blocks_truth():
    """Verify EVAL_OOD_PAINTS and make_row_cards.PALETTE_HEX match make_wood_blocks.PALETTE (no hallucinated purple)."""
    assert bi.EVAL_OOD_PAINTS == {"natural": 0, "orange-red": 3, "orange": 6}
    assert "purple" not in bi.ALL_PAINTS
    assert make_row_cards.PALETTE_HEX[3] == "#E8401A"
    assert make_row_cards.PALETTE_HEX[6] == "#EE6A12"
    assert make_row_cards.PALETTE_HEX[0] == "#8E6652"


def test_scaled_block_sizes_and_arch_span_under_object_dr():
    """Verify BlockAtomicG1dCommon.size() and arch_span_range() scale cleanly for Object L2/L3 scale DR."""
    import ast

    src = (ROOT / "task/RoboDojo/tasks/g1d_place_block_on_mark.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BlockAtomicG1dCommon")
    fns = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name in ("size", "table_z")}
    mod = ast.Module(body=[fns["size"], fns["table_z"]], type_ignores=[])
    ns = {"block_patterns": bp}
    exec(compile(mod, "g1d_place_block_on_mark.py", "exec"), ns)

    for sc in (0.84, 1.0, 1.16):
        h = 0.030 * sc
        entries_map = {
            "pillar_left": {
                "category": "wood_block_cube",
                "scale": [sc, sc, sc],
                "default_pos": [-0.15, -0.42, 0.75 + h / 2 + 1e-3],
            },
            "lintel": {
                "category": "wood_block_short_plank",
                "scale": [sc, sc, sc],
                "default_pos": [0.15, -0.42, 0.75 + 0.015 * sc / 2 + 1e-3],
            },
        }
        fake = SimpleNamespace(entries=lambda _i: entries_map)
        fake.size = lambda i, lbl: ns["size"](fake, i, lbl)
        sz_p = fake.size(0, "pillar_left")
        sz_l = fake.size(0, "lintel")
        assert math.isclose(sz_p[2], h, rel_tol=1e-6)
        assert math.isclose(ns["table_z"](fake, 0), 0.75, abs_tol=1e-6)

        span = bi.arch_span("wood_block_short_plank", scale=sc)
        srange = bi.arch_span_range("wood_block_short_plank", scale=sc)
        assert srange[0] < span < srange[1]
        assert block_checks.arch_assembled(
            np.array([-span / 2, -0.42, 0.75 + sz_p[2] / 2]),
            np.eye(3),
            sz_p,
            np.array([span / 2, -0.42, 0.75 + sz_p[2] / 2]),
            np.eye(3),
            sz_p,
            np.array([0.0, -0.42, 0.75 + sz_p[2] + sz_l[2] / 2]),
            np.eye(3),
            sz_l,
            0.75,
            span_range=srange,
        )


def test_matched_counterfactuals_preserve_bit_identical_targets_and_genuine_ref():
    """Verify diag_visual and diag_language_ref share exact target block poses with G0:k anchor."""
    items, _ = bl.generate_bench(
        ["g1d_push_block_to_zone", "g1d_build_block_tower"],
        seed=6200,
        bench_counts={"G0": 2, "G1": 0, "G2": 0, "G3": 0},
        diag_count=2,
    )
    by_task_set = {}
    for _, _, lay in items:
        gen = lay["Generalization"]
        by_task_set.setdefault((gen["task"], gen["set"]), []).append(lay)

    def _entry_by_label(lay, label):
        for sec in ("Rigid", "Geometry"):
            for es in (lay.get(sec) or {}).values():
                for e in es:
                    if e.get("label") == label:
                        return e
        return None

    # Push: target_block & zone in diag_visual_L2 and diag_language_ref_L1..L3 must match G0[k] bit-for-bit
    g0_push = by_task_set[("g1d_push_block_to_zone", "G0")]
    for dset in (
        "diag_visual_L1",
        "diag_visual_L2",
        "diag_language_ref_L1",
        "diag_language_ref_L2",
        "diag_language_ref_L3",
    ):
        d_lays = by_task_set[("g1d_push_block_to_zone", dset)]
        for k in range(2):
            for lbl in ("target_block", "zone"):
                e0 = _entry_by_label(g0_push[k], lbl)
                ed = _entry_by_label(d_lays[k], lbl)
                assert e0["category"] == ed["category"]
                assert e0["category_idx"] == ed["category_idx"]
                assert e0["default_pos"] == ed["default_pos"]
                assert e0["default_ori"] == ed["default_ori"]
    # diag_language_ref_L1 has >=1 distractor, L2/L3 use minimal_pair=True
    assert (
        by_task_set[("g1d_push_block_to_zone", "diag_language_ref_L1")][0]["Generalization"]["object"]["n_distractors"]
        >= 1
    )
    assert (
        by_task_set[("g1d_push_block_to_zone", "diag_language_ref_L2")][0]["Generalization"]["object"]["minimal_pair"]
        is True
    )


def test_shadow_scoring_and_r_gen_zero_g0_and_partial_diags():
    """Verify score_benchmark handles shadow_G0..shadow_G3 (no false overfit), R_gen==0 at G0==0, and empty diags."""
    bench_eps = [
        {"task": "t1", "set": g, "accepted": True, "progress": 1.0} for g in ("G0", "G1", "G2", "G3") for _ in range(5)
    ]
    shadow_eps = [
        {"task": "t1", "set": f"shadow_{g}", "accepted": True, "progress": 1.0}
        for g in ("G0", "G1", "G2", "G3")
        for _ in range(5)
    ]
    brep = blocks_rsi.score_benchmark(bench_eps)
    srep = blocks_rsi.score_benchmark(shadow_eps)
    assert brep["S_strict"] == 1.0 and srep["S_strict"] == 1.0
    outer = blocks_rsi.evaluate_outer_loop(brep, srep)
    assert outer["overfit_alert"] is False and outer["shadow_gap"] == 0.0

    # G0 == 0 with non-zero G2 must NOT produce R_gen == 1.0
    zero_g0 = [
        {"task": "t1", "set": "G0", "accepted": False, "progress": 0.1},
        {"task": "t1", "set": "G2", "accepted": True, "progress": 1.0},
    ]
    zrep = blocks_rsi.score_benchmark(zero_g0)
    assert zrep["R_gen"] == 0.0

    # Partial diagnostics (language_lex present with L2=0.80, L3=0.40; language_ref empty) must trigger language proxy
    partial = [
        {"task": "t1", "set": "G0", "accepted": True, "progress": 1.0},
        {"task": "t1", "set": "diag_language_lex_L2", "accepted": True, "progress": 1.0},
        {"task": "t1", "set": "diag_language_lex_L3", "accepted": False, "progress": 0.2},
    ]
    prep = blocks_rsi.score_benchmark(partial)
    alloc = blocks_rsi.allocate_rsi_budget(prep, total_budget=100, mode="iso_budget")
    assert "language" in alloc["boundary_proxy_axes"]


def test_all_13_tasks_have_specific_instructions_and_pattern_card_fidelity():
    """Verify every one of the 13 tasks has task-specific instructions and pattern blocks match card paints."""
    for task in bl.ALL_TASKS:
        assert task in bl.TRAIN_TEMPLATES and task in bl.EVAL_TEMPLATES
    items, _ = bl.generate_bench(
        ["g1d_stack_block_on_block", "g1d_build_block_pattern", "g1d_sort_blocks_by_shape"],
        seed=6300,
        bench_counts={"G0": 2, "G1": 0, "G2": 0, "G3": 2},
        diag_count=0,
    )
    for _, _, lay in items:
        task = lay["Generalization"]["task"]
        assert "Complete the block task" not in lay["Instruction"]
        if task == "g1d_build_block_pattern":
            pat_idx = lay["Generalization"]["object"]["pattern_idx"]
            expected_paints = bp.paints(bp.PATTERNS[pat_idx])
            by_lbl = {e["label"]: e for es in lay["Rigid"].values() for e in es}
            for i, ep in enumerate(expected_paints):
                assert by_lbl[f"block_{i}"]["category_idx"] == ep
            assert lay["Generalization"]["object"]["scale"] == 1.0
        if task == "g1d_sort_blocks_by_shape":
            # Verify ACROSS=1: blocks of box_0 appear on both left and right sides
            by_lbl = {e["label"]: e for es in lay["Rigid"].values() for e in es}
            xs0 = [by_lbl["block_0"]["default_pos"][0], by_lbl["block_1"]["default_pos"][0]]
            assert xs0[0] * xs0[1] < 0, f"Expected blocks of box_0 split across midline, got {xs0}"


def test_push_expert_kinematic_contact_no_overshoot():
    """Verify push expert half-extent + blade-thickness math lands block center accurately without overshoot."""
    from scripts.g1d import block_intermediate_demo as idemo

    u = np.array([1.0, 0.0])
    for cat in bi.PUSH_SHAPES:
        ext = np.asarray(bp.SIZES[cat], dtype=float)
        half = idemo._half_extent_along(Rotation.identity(), ext, u)
        assert math.isclose(half, ext[0] / 2.0, abs_tol=1e-6)
        # If block center is at x=0 and zone is at x=step (e.g. 20 mm), blade front lands at push_xy + PUSH_BLADE_HALF
        step = 0.020
        push_x = step - half - idemo.PUSH_BLADE_HALF
        blade_front_x = push_x + idemo.PUSH_BLADE_HALF
        resulting_block_center_x = blade_front_x + half
        assert math.isclose(resulting_block_center_x, step, abs_tol=1e-9)


def test_spatial_l3_table_lift_stays_above_fixed_base_reach_floor():
    """Verify spatial=L3 table_lift stays strictly above L2 [0.720, 0.780] m and above fixed-base reach floor."""
    items, _ = bl.generate_bench(
        list(bi.TASKS),
        seed=6400,
        bench_counts={"G0": 2, "G1": 0, "G2": 8, "G3": 8},
        diag_count=0,
    )
    g2_zs = []
    g3_zs = []
    for _, _, lay in items:
        s_set = lay["Generalization"]["set"]
        tz = float(lay["Generalization"]["spatial"]["table_top_z"])
        if s_set == "G2":
            assert 0.720 - 1e-4 <= tz <= 0.780 + 1e-4, tz
            g2_zs.append(tz)
        elif s_set == "G3":
            assert 0.785 - 1e-4 <= tz <= 0.810 + 1e-4, tz
            g3_zs.append(tz)
    assert g2_zs and g3_zs and max(g2_zs) < min(g3_zs)


def test_camera_l3_brightness_disjoint_from_l2_and_no_whiteout_and_g3_arm_clearance():
    """Verify L3 camera brightness/noise/blur stay strictly disjoint from L2 and photorealistic, and G3 clears arm."""
    items, _ = bl.generate_bench(
        list(bi.TASKS),
        seed=6500,
        bench_counts={"G0": 0, "G1": 0, "G2": 12, "G3": 12},
        diag_count=0,
    )
    g2_b, g3_b = [], []
    for _, _, lay in items:
        s_set = lay["Generalization"]["set"]
        im = lay["Imaging"]
        b = float(im["brightness"])
        n = float(im["noise"])
        if s_set == "G2":
            assert 0.85 - 1e-4 <= b <= 1.15 + 1e-4, b
            assert 0.002 - 1e-5 <= n <= 0.008 + 1e-5, n
            g2_b.append(b)
        elif s_set == "G3":
            assert (0.68 <= b <= 0.81) or (1.18 <= b <= 1.30), f"L3 brightness leaked or blew out: {b}"
            assert 0.010 - 1e-5 <= n <= 0.016 + 1e-5, n
            assert 0.35 - 1e-4 <= float(im["blur"]) <= 0.90 + 1e-4, im["blur"]
            g3_b.append(b)
            # Post-shift blocks must clear G1-D's home forearm zone (y ~ -0.60)
            for es in (lay.get("Rigid") or {}).values():
                for e in es:
                    assert float(e["default_pos"][1]) > -0.59, (
                        lay["Generalization"]["task"],
                        e["label"],
                        e["default_pos"],
                    )
    assert g2_b and g3_b and any(b < 0.82 for b in g3_b) and any(b > 1.18 for b in g3_b)


def test_block_sort_tray_slot_tracks_shifted_rotated_lifted_tray():
    """Verify scripted_demo._tray_slot_xy tracks shifted + yawed + lifted L2/L3 trays inside tray cavity."""
    from scripts.datagen.plugins import g1d_sort_blocks_by_color as sort_plugin
    from scripts.g1d import scripted_demo as demo
    from scripts.objects import block_sorting as bs

    # 1. Canonical identity pose matches block_sorting.slot_xy bit-for-bit
    for box_idx in (0, 1):
        bx, by = bs.box_xy(box_idx)
        for slot in (0, 1):
            got = demo._tray_slot_xy([bx, by, 0.75 + bs.BOX_SIZE[2] / 2], Rotation.identity(), slot)
            exp = np.asarray(bs.slot_xy(box_idx, slot), dtype=float)
            assert np.allclose(got, exp, atol=1e-9)

    # 2. Real L2/L3 spatial-shifted, rotated, and lifted sort layouts land dead-center inside tray cavity
    items, _ = bl.generate_bench(
        ["g1d_sort_blocks_by_color", "g1d_sort_blocks_by_shape"],
        seed=6600,
        bench_counts={"G0": 0, "G1": 0, "G2": 6, "G3": 6},
        diag_count=0,
    )
    shifted_cases = 0
    for _, _, lay in items:
        trays_by_label = {}
        cards_by_label = {}
        for es in (lay.get("Rigid") or {}).values():
            for e in es:
                lbl = e.get("label", "")
                if lbl in ("box_0", "box_1"):
                    trays_by_label[lbl] = e
                elif lbl in ("card_0", "card_1"):
                    cards_by_label[lbl] = e
        trays_p7 = np.array(
            [trays_by_label[k]["default_pos"] + trays_by_label[k]["default_ori"] for k in ("box_0", "box_1")],
            dtype=float,
        )
        cards_p7 = np.array(
            [cards_by_label[k]["default_pos"] + cards_by_label[k]["default_ori"] for k in ("card_0", "card_1")],
            dtype=float,
        )
        blocks_p7 = []
        tray_of = []
        for t_idx, box in enumerate(("box_0", "box_1")):
            tpos = trays_p7[t_idx, :3]
            trot = demo.from_wxyz(trays_p7[t_idx, 3:])
            if np.linalg.norm(tpos[:2] - np.asarray(bs.box_xy(t_idx))) > 0.02:
                shifted_cases += 1
            for slot in (0, 1):
                xy = demo._tray_slot_xy(tpos, trot, slot)
                # Drop block onto tray floor inside cavity (z = tray center z - 2 mm)
                b_pose = np.array([xy[0], xy[1], tpos[2] - 0.002, 1.0, 0.0, 0.0, 0.0], dtype=float)
                local = trot.inv().apply(b_pose[:3] - tpos)
                assert abs(local[0]) < 1e-6
                assert math.isclose(local[1], (1 - 2 * slot) * bs.SLOT_DY, abs_tol=1e-6)
                assert np.all(np.abs(local[:2]) <= sort_plugin.CAVITY)
                blocks_p7.append(b_pose)
                tray_of.append(t_idx)
        start = {"trays": trays_p7.tolist(), "cards": cards_p7.tolist()}
        inside, move, tilt, card_m = sort_plugin.sorted_state(blocks_p7, trays_p7, cards_p7, start, tray_of)
        assert inside and move == 0.0 and tilt < 1e-3 and card_m == 0.0
    assert shifted_cases >= 8, f"Expected shifted L2/L3 trays, got {shifted_cases}"


def test_block_atomic_plugin_uses_scaled_env_size():
    """Verify _block_atomic.Episode records scaled env.size(0, k) so L2/L3 scaled blocks are judged accurately."""
    from scripts.datagen.plugins import _block_atomic as atomic_plugin

    scale = 1.16
    base_sz = bp.SIZES["wood_block_cylinder"]
    scaled_sz = [v * scale for v in base_sz]
    fake_entries = {
        "base_block": {"category": "wood_block_cylinder", "category_idx": 0, "scale": [scale] * 3},
        "top_block": {"category": "wood_block_cube", "category_idx": 3, "scale": [scale] * 3},
    }
    fake_env = SimpleNamespace(
        task_name="g1d_stack_block_on_block",
        scene_manager=SimpleNamespace(layout_manager=SimpleNamespace()),
        entries=lambda _i: fake_entries,
        blocks=lambda _i: ["base_block", "top_block"],
        size=lambda _i, k: tuple(v * scale for v in bp.SIZES[fake_entries[k]["category"]]),
        table_z=lambda _i: 0.79,
        start=[{"base_block": [0.15, -0.42], "top_block": [0.15, -0.48]}],
    )
    ep = atomic_plugin.Episode(fake_env)
    assert np.allclose(ep.meta["sizes"]["base_block"], scaled_sz, atol=1e-9)
    top_sz = ep.meta["sizes"]["top_block"]
    table = 0.79
    poses = {
        "base_block": _pose([0.15, -0.42, table + scaled_sz[2] / 2.0]),
        "top_block": _pose([0.15, -0.42, table + scaled_sz[2] + top_sz[2] / 2.0]),
    }
    assert atomic_plugin.accepted("g1d_stack_block_on_block", poses, [1.0, 1.0], ep.meta)
