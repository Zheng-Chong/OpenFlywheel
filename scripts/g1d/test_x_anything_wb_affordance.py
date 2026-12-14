"""Unit tests for Phase B: Dex1-1 affordance pool expansion (D3), 19D WB AffordanceGraspRobot wiring,
g1d_put_anything_in_affordance / g1d_sort_anything_wb plugins, and verify_affordance_sim chunking/resume."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.datagen import early_abort, sort_anything_layouts as sal
from scripts.datagen.plugins import (
    g1d_put_anything_in_affordance as put_aff_plugin,
    g1d_sort_anything_wb as sort_wb_plugin,
)
from scripts.datagen.test_pick_anything_layouts import fake_assets
from scripts.datagen.test_place_anything import fake_receptacle_assets
from scripts.g1d import affordance_grasp, place_v42, x_anything_wb
from scripts.objects import (
    affordance as aff,
    handover_anything as ho,
    pick_anything as pa_pick,
    verify_affordance_sim as verify_sim,
)


def _quat_wxyz(rot: Rotation) -> list[float]:
    xyzw = rot.as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _write_asset(
    root: Path,
    lib: str,
    cat: str,
    idx: int,
    *,
    size=(0.09, 0.11, 0.12),
    mass=0.22,
    family="mug",
    name="ceramic mug",
    source: dict | None = None,
    usd="object.usd",
):
    folder = root / "Object" / lib / "Rigid" / cat / f"{idx:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    meta: dict = {"physics": {"size": list(size), "mass": mass}}
    if source is not None:
        meta["source"] = source
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "description.json").write_text(
        json.dumps(
            {
                "names": {
                    "category": {"en": family, "zh": "杯子"},
                    "en": [name, f"plain {name}", f"plain {name} #{idx}"],
                    "zh": ["杯子", "普通杯子", f"普通杯子{idx}"],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if usd:
        (folder / usd).write_bytes(b"#usda 1.0\n")
    return folder


# ---------------------------------------------------------------------------
# 1. D3 clean commercial candidate pool rules & handover width guard
# ---------------------------------------------------------------------------


def test_d3_scan_filters_noncommercial_multibody_unvalidated_and_sand3d_simready(tmp_path: Path):
    # Good wide 110 mm mug (outside v1 68 mm narrow rule, inside D3 10-150 mm rule)
    _write_asset(tmp_path, "RoboDojo", "simready_mug", 1, size=(0.11, 0.13, 0.12), mass=0.25)
    # Good tall 250 mm bottle (inside D3 h<=260 mm, long<=280 mm)
    _write_asset(tmp_path, "Real2Sim", "tall_pitcher", 0, size=(0.08, 0.14, 0.25), mass=0.45)
    # Good sand3d-articraft (NOT sand3d-simready -> kept)
    _write_asset(
        tmp_path,
        "RoboDojo",
        "sand3d_tool",
        0,
        size=(0.04, 0.12, 0.04),
        mass=0.15,
        source={"dataset": "Sandflow/sand3d-articraft", "license": "CC-BY-4.0"},
    )
    # Excluded: sand3d-simready 64-vertex hull duplicate
    _write_asset(
        tmp_path,
        "RoboDojo",
        "sand3d_mug",
        0,
        size=(0.09, 0.10, 0.10),
        mass=0.20,
        source={"dataset": "Sandflow/sand3d-simready", "license": "CC-BY-4.0"},
    )
    # Excluded: multi_body
    _write_asset(
        tmp_path,
        "RoboDojo",
        "obja_assembled",
        0,
        size=(0.08, 0.08, 0.08),
        mass=0.20,
        source={"physics_kind": "multi_body", "license": "CC-BY-4.0"},
    )
    # Excluded: runtime_validated=False
    _write_asset(
        tmp_path,
        "RoboDojo",
        "obja_unval",
        0,
        size=(0.06, 0.06, 0.06),
        mass=0.10,
        source={"runtime_validated": False, "license": "CC-BY-4.0"},
    )
    # Excluded: noncommercial by prefix and by NC license
    _write_asset(tmp_path, "RoboDojo", "geniesim_cup", 0, size=(0.06, 0.06, 0.09), mass=0.12)
    _write_asset(tmp_path, "RoboDojo", "partnet_jar", 0, size=(0.06, 0.06, 0.09), mass=0.12)
    _write_asset(
        tmp_path,
        "RoboDojo",
        "obja_nc_item",
        0,
        size=(0.06, 0.06, 0.09),
        mass=0.12,
        source={"license": "CC-BY-NC-4.0"},
    )
    # Excluded: too wide (160 mm > 150 mm) or too heavy (0.55 kg > 0.50 kg)
    _write_asset(tmp_path, "RoboDojo", "simready_pot", 0, size=(0.16, 0.18, 0.12), mass=0.30)
    _write_asset(tmp_path, "RoboDojo", "simready_heavy", 0, size=(0.08, 0.08, 0.08), mass=0.55)

    found = pa_pick.scan(
        tmp_path,
        rules=pa_pick.AFFORDANCE_POOL_RULES,
        commercial_only=True,
        exclude_multi_body=True,
        exclude_unvalidated=True,
        dedup_sand3d_simready=True,
    )
    cats = {o["cat"] for o in found}
    assert cats == {"simready_mug", "tall_pitcher"}

    # Opting into exclude_sand3d=False retains unique Sand3D assets while still deduping SimReady overlaps
    found_with_s3d = pa_pick.scan(
        tmp_path,
        rules=pa_pick.AFFORDANCE_POOL_RULES,
        commercial_only=True,
        exclude_multi_body=True,
        exclude_unvalidated=True,
        dedup_sand3d_simready=True,
        exclude_sand3d=False,
    )
    assert {o["cat"] for o in found_with_s3d} == {"simready_mug", "tall_pitcher", "sand3d_tool"}

    # Default scan(tmp_path) enforces legacy POOL_RULES (narrow <= 68 mm) and excludes untextured Sand3D
    legacy = pa_pick.scan(tmp_path)
    legacy_cats = {o["cat"] for o in legacy}
    assert "simready_mug" not in legacy_cats
    assert "tall_pitcher" not in legacy_cats
    assert "sand3d_tool" not in legacy_cats


def test_handover_suits_guards_wide_objects_from_expanded_pool():
    narrow_long = {"cat": "obja_bottle", "idx": 1, "size": [0.055, 0.16, 0.055], "mass": 0.25}
    wide_long = {"cat": "simready_bowl", "idx": 1, "size": [0.12, 0.16, 0.07], "mass": 0.25}
    assert ho.suits(narrow_long) is True
    assert ho.suits(wide_long) is False


def test_affordance_resolve_pool_asset_dir_prefers_real2sim_over_robodojo(tmp_path: Path):
    r2s = _write_asset(tmp_path, "Real2Sim", "mug", 3)
    _write_asset(tmp_path, "RoboDojo", "mug", 3)
    resolved = aff._resolve_pool_asset_dir(tmp_path, "mug", 3)
    assert resolved == r2s


# ---------------------------------------------------------------------------
# 2. verify_affordance_sim chunking & --skip-verified resume
# ---------------------------------------------------------------------------


def test_verify_affordance_sim_skip_verified_and_chunked_writeback(tmp_path: Path):
    aff_dir = tmp_path / "aff"
    aff_dir.mkdir()
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()

    manifest = []
    for i in range(4):
        adir = assets_dir / f"obj_{i}"
        adir.mkdir()
        (adir / "object.usd").write_text("#usda 1.0\n", encoding="utf-8")
        ap = aff_dir / f"obj_{i}.json"
        g0 = {
            "id": "g000",
            "position": [0.0, 0.0, 0.02],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "width": 0.03,
            "score": 0.80,
            "part_tag": "body_top",
            "verified": False,
        }
        if i == 0:
            # Already verified with sim_metrics -> must be skipped when --skip-verified is passed
            g0["verified"] = True
            g0["sim_score"] = 0.99
            g0["sim_metrics"] = {"lift_height_m": 0.15, "slip_m": 0.0, "slip_deg": 0.0, "reason": "pre_existing"}
        ap.write_text(json.dumps({"asset_id": f"Rigid/test/{i:05d}", "grasps": {"dex1_1": [g0]}}), encoding="utf-8")
        manifest.append(
            {
                "asset_id": f"Rigid/test/{i:05d}",
                "asset_dir": str(adir),
                "affordance_path": str(ap),
                "status": "ok",
                "grasps": 1,
            }
        )
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    rc = verify_sim.main(["--manifest", str(mpath), "--dry-run", "--max-parallel", "2", "--skip-verified"])
    assert rc == 0

    # Entry 0 preserved untouched
    d0 = json.loads((aff_dir / "obj_0.json").read_text(encoding="utf-8"))
    assert d0["grasps"]["dex1_1"][0]["sim_metrics"]["reason"] == "pre_existing"
    # Entries 1..3 verified via DryRunVerifier
    for i in (1, 2, 3):
        di = json.loads((aff_dir / f"obj_{i}.json").read_text(encoding="utf-8"))
        assert di["grasps"]["dex1_1"][0]["verified"] is True
        assert di["grasps"]["dex1_1"][0]["sim_metrics"]["reason"] == "dry_run_ok"


# ---------------------------------------------------------------------------
# 3. 19D WB AffordanceGraspRobot wiring (Pick / Place / Put / Sort) & Plugins
# ---------------------------------------------------------------------------


def test_wb_robot_classes_inherit_affordance_and_wholebody_mro(monkeypatch: pytest.MonkeyPatch):
    assert issubclass(x_anything_wb.PickRobotWB, affordance_grasp.AffordanceGraspRobot)
    assert issubclass(x_anything_wb.PlaceRobotWB, affordance_grasp.AffordanceGraspRobot)
    assert issubclass(x_anything_wb.PutRobotWB, affordance_grasp.AffordanceGraspRobot)
    assert issubclass(x_anything_wb.SortRobotWB, affordance_grasp.AffordanceGraspRobot)

    assert "base" in x_anything_wb.PlaceRobotWB.affordance_exclude_tags
    assert "neck" in x_anything_wb.PutRobotWB.affordance_prefer_tags
    assert x_anything_wb.PutRobotWB.slender_deep is True
    assert x_anything_wb.PlaceRobotWB.slender_deep is False

    # Verify PlaceRobotWB._command preserves body keys while placing=True (WholebodyMixin wraps ik_within)
    monkeypatch.setattr(place_v42, "ik_within", lambda arm, pt, rot: np.ones(7) * 0.25)
    robot = x_anything_wb.PlaceRobotWB.__new__(x_anything_wb.PlaceRobotWB)
    robot.placing = True
    robot.hold = {"right_arm": np.zeros(7)}
    robot.grip = {"right_grip": [0.0]}
    robot.body = {"waist_joint_state": [0.0, 0.2], "lift_joint_state": [0.15]}
    robot.step = 0
    robot._advance = lambda key: None
    arm = SimpleNamespace(arm_key="right_arm", grip_key="right_grip", grasp_point=lambda: np.zeros(3))
    cmd = robot._command(arm, np.array([0.1, -0.3, 0.8]), Rotation.identity(), 0.0)
    assert np.allclose(cmd["right_arm"], 0.25)
    assert cmd["waist_joint_state"] == [0.0, 0.2]
    assert cmd["lift_joint_state"] == [0.15]


def test_wb_place_robot_prefers_affordance_on_wide_object_and_falls_back_to_bbox():
    """PlaceRobotWB routes narrow BBox when affordance set-down fails, and never selects impossible >70 mm BBox."""
    arm = SimpleNamespace(arm_key="right_arm", grip_key="right_grip")
    rot_top = Rotation.from_matrix(np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))

    aff_cand = (arm, rot_top, np.array([0.16, -0.36, 0.82]), 0.018, "aff:handle:g000")
    wide_bbox = (arm, rot_top, np.array([0.12, -0.36, 0.80]), 0.120, "v3")
    narrow_bbox = (arm, rot_top, np.array([0.12, -0.36, 0.80]), 0.045, "v3")

    robot = x_anything_wb.PlaceRobotWB.__new__(x_anything_wb.PlaceRobotWB)
    robot.planner = affordance_grasp.AffordancePlanner(gripper_type="dex1_1")
    robot.routing = True
    robot.spot = SimpleNamespace()
    robot.reach = {"right_arm": SimpleNamespace()}  # no fk -> _can_route is False -> falls to miss() check
    robot.env = SimpleNamespace(place_route=[])
    robot.miss = lambda c, lift: (0.002, 1.0) if "aff:" in c[4] else (0.05, 10.0)

    chosen, miss = robot.choose([aff_cand, wide_bbox], lift=0.10)
    assert chosen[4] == "aff:handle:g000"
    assert miss == (0.002, 1.0)

    # When route() succeeds for affordance candidate, it is chosen directly with place_route logged
    robot.routing = True
    robot.env.place_route = []
    robot._can_route = lambda c: True
    robot.route = lambda c, lift: (0.003, 0.004, 0.005) if "aff:" in c[4] else (0.004, 0.005, 0.006)
    chosen2, miss2 = robot.choose([aff_cand, wide_bbox], lift=0.10)
    assert chosen2[4] == "aff:handle:g000"
    assert miss2 is None
    assert len(robot.env.place_route) == 1 and robot.env.place_route[0]["ok"] is True

    # Narrow object (width <= 70 mm): if affordance route fails at set-down while BBox route succeeds, pick BBox!
    robot.routing = True
    robot.env.place_route = []
    robot.route = lambda c, lift: (0.003, 0.060, 0.080) if "aff:" in c[4] else (0.004, 0.005, 0.006)
    chosen_narrow, miss_narrow = robot.choose([aff_cand, narrow_bbox], lift=0.10)
    assert chosen_narrow[4] == "v3"
    assert miss_narrow is None
    assert [r["grasp"] for r in robot.env.place_route] == ["aff:handle:g000", "v3"]

    # Wide object (width = 120 mm > 70 mm): even if BBox route ignores jaw width and returns ok,
    # PlaceRobotWB MUST NOT pick the physically impossible 120 mm BBox over the grasp-reachable affordance!
    robot.routing = True
    robot.env.place_route = []
    robot.route = lambda c, lift: (0.003, 0.060, 0.080) if "aff:" in c[4] else (0.004, 0.005, 0.006)
    chosen_wide, miss_wide = robot.choose([aff_cand, wide_bbox], lift=0.10)
    assert chosen_wide[4] == "aff:handle:g000"
    assert miss_wide == (0.002, 1.0)
    assert [r["grasp"] for r in robot.env.place_route] == ["aff:handle:g000"]

    # Wide object when affordance miss slightly exceeds GRASP_TOL (e.g. Try 1+ / PickRobotWB):
    # AffordanceGraspRobot.choose() must pick best-miss affordance instead of impossible 120 mm BBox.
    robot.routing = False
    robot.miss = lambda c, lift: (0.020, 4.0) if "aff:" in c[4] else (0.002, 1.0)
    chosen_best_aff, miss_best_aff = robot.choose([aff_cand, wide_bbox], lift=0.10)
    assert chosen_best_aff[4] == "aff:handle:g000"
    assert miss_best_aff == (0.020, 4.0)

    # When NO affordance candidates exist on a narrow object, BBox route runs identically to PlaceRobot43
    robot.routing = True
    robot.env.place_route = []
    chosen3, miss3 = robot.choose([narrow_bbox], lift=0.10)
    assert chosen3[4] == "v3"
    assert miss3 is None
    assert len(robot.env.place_route) == 1 and robot.env.place_route[0]["grasp"] == "v3"


def test_wb_sort_robot_aim_switches_part_tag_policy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("scripts.g1d.sort_v43.SlotSpot", lambda *a, **kw: SimpleNamespace(kind=a[3]["kind"]))
    robot = x_anything_wb.SortRobotWB.__new__(x_anything_wb.SortRobotWB)
    robot.aim("item_0", "receptacle_0", {"kind": "container"}, np.zeros(3))
    assert robot.item == "item_0"
    assert robot.slender_deep is True
    assert robot.affordance_prefer_tags == affordance_grasp.TASK_PART_POLICIES["put"]["prefer_tags"]

    robot.aim("item_1", "receptacle_1", {"kind": "support"}, np.zeros(3))
    assert robot.item == "item_1"
    assert robot.slender_deep is False
    assert robot.affordance_prefer_tags == affordance_grasp.TASK_PART_POLICIES["place"]["prefer_tags"]


def test_put_affordance_and_sort_wb_plugins_and_early_abort():
    assert put_aff_plugin.TASK == "g1d_put_anything_in"
    assert put_aff_plugin.KIND == "container"
    assert put_aff_plugin.Episode.task == "g1d_put_anything_in"
    assert put_aff_plugin.Episode.kind == "container"
    assert put_aff_plugin.Episode.expert is affordance_grasp.put_anything_in_affordance_actions
    assert callable(put_aff_plugin.audit)

    assert sort_wb_plugin.TASK == "g1d_sort_anything"
    assert sort_wb_plugin.STEP_LIM == 4200
    assert callable(sort_wb_plugin.audit)

    assert "scripts.datagen.plugins.g1d_pick_anything_affordance" in early_abort.PICK
    assert "scripts.datagen.plugins.g1d_place_anything_affordance" in early_abort.PLACE
    assert "scripts.datagen.plugins.g1d_put_anything_in_affordance" in early_abort.PLACE
    assert "scripts.datagen.plugins.g1d_sort_anything_wb" in early_abort.SORT


def test_sort_anything_layouts_wholebody_flag(tmp_path: Path):
    from scripts.objects import place_anything as pa

    pool = pa_pick.commercial(pa_pick.load_pool())
    recs = pa.load_receptacles(pa.RECEPTACLES_R80)
    fake_assets(tmp_path, pool)
    fake_receptacle_assets(tmp_path, recs)
    gen = sal.Generator(tmp_path, pool=pool, receptacles=recs, wholebody=True)
    lay = gen.layout("g1d", 1300, 0)
    assert "wholebody" in lay["Generalization"]
    assert "init_joint_pos" in lay["Robot"]
    assert math.isfinite(lay["Generalization"]["wholebody"]["table_top_z"])


def test_stage1_floor_clearance_filters_vertical_under_table_grasps():
    """Stage 1 must reject floor-penetrating grasps (|closing_z|~1) so valid top/edge grasps survive NMS."""
    from scripts.objects.affordance import GRIPPER_SPECS, sample_antipodal_grasps

    def _box_mesh(sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
        hx, hy = sx / 2, sy / 2
        verts = np.array(
            [
                [-hx, -hy, 0.0],
                [hx, -hy, 0.0],
                [hx, hy, 0.0],
                [-hx, hy, 0.0],
                [-hx, -hy, sz],
                [hx, -hy, sz],
                [hx, hy, sz],
                [-hx, hy, sz],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [1, 2, 6],
                [1, 6, 5],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int64,
        )
        return verts, faces

    spec = GRIPPER_SPECS["dex1_1"]
    # 50x120x35 mm flat box resting at z=0: top/bottom faces are 35 mm apart (vertical closing penetrates floor),
    # while X faces are 50 mm apart (valid top-down grasps).
    v, f = _box_mesh(0.050, 0.120, 0.035)
    grasps = sample_antipodal_grasps(v, f, gripper_type="dex1_1", n_surface_samples=300, max_grasps=16, seed=7)
    assert len(grasps) > 0
    for g in grasps:
        pos = np.asarray(g["position"], dtype=np.float64)
        rot = verify_sim.quat_wxyz_to_rot(g["quaternion_wxyz"]).as_matrix()
        ok, reason = verify_sim.check_floor_clearance(pos, rot, float(g["width"]), spec, floor_z=0.0)
        assert ok, f"Stage 1 emitted floor-colliding grasp: {reason} ({g})"

    # 120x120x35 mm wide flat slab resting at z=0: only vertical top-bottom pairs are <=70 mm -> all penetrate floor
    v_wide, f_wide = _box_mesh(0.120, 0.120, 0.035)
    grasps_wide = sample_antipodal_grasps(
        v_wide, f_wide, gripper_type="dex1_1", n_surface_samples=200, max_grasps=16, seed=7
    )
    assert grasps_wide == []


def test_detect_z_symmetry_high_poly_open_arc_uses_kdtree_without_oom():
    """High-poly open-arc meshes (like headsets) must not O(N^2)-explode in _detect_discrete_vertex_symmetry."""
    from scripts.objects.affordance import detect_symmetry

    rng = np.random.default_rng(42)
    theta = rng.uniform(-0.4 * np.pi, 0.4 * np.pi, size=15000)
    r = rng.uniform(0.05, 0.06, size=15000)
    z = rng.uniform(0.0, 0.15, size=15000)
    verts = np.column_stack([r * np.cos(theta), r * np.sin(theta), z])
    sym = detect_symmetry(verts)
    assert sym["z_axis"] == "none"
    assert sym["fold"] == 1


def test_dex1_affordance_pool_r96_contract_and_all_task_layouts(tmp_path: Path):
    """Committed dex1_affordance_pool_r96.json meets D3 commercial + Stage-2 verified contract and builds layouts."""
    from scripts.datagen import (
        handover_anything_layouts as hal,
        pick_anything_layouts as pal,
        place_anything_layouts as plal,
    )
    from scripts.objects import handover_anything as ha, object_names, place_anything as pa

    assert pa_pick.POOL_AFFORDANCE_R96.is_file()
    doc = json.loads(pa_pick.POOL_AFFORDANCE_R96.read_text(encoding="utf-8"))
    pool = pa_pick.load_pool(pa_pick.POOL_AFFORDANCE_R96)
    names = object_names.load()

    assert doc["release"] == 96
    assert doc["commercial_only"] is True
    assert doc["stage2_verified_only"] is True
    assert len(pool) >= 1000
    assert len({o["family"] for o in pool}) >= 70

    n_mid = 0
    n_wide = 0
    for o in pool:
        assert not pa_pick.is_noncommercial(o["cat"]), f"noncommercial leak: {o['cat']}"
        assert not o["cat"].startswith(("geniesim_", "partnet_"))
        assert f"Rigid/{o['cat']}/{o['idx']:05d}" in names, f"missing object_names entry: {o['cat']}/{o['idx']:05d}"
        assert o.get("verified_grasps", 0) >= 1
        assert pa_pick.graspable(o["size"], o["mass"], rules=pa_pick.AFFORDANCE_POOL_RULES)
        narrow = min(o["size"][:2])
        if 0.068 < narrow <= 0.105:
            n_mid += 1
        elif narrow > 0.105:
            n_wide += 1
    assert n_mid >= 200 and n_wide >= 50

    # Handover guard: suits() AND order() must reject every >68 mm object in the expanded D3 pool
    for o in pool:
        if min(o["size"][:2]) > pa_pick.POOL_RULES["width"][1]:
            assert not ha.suits(o)

    recs = pa.load_receptacles(pa.RECEPTACLES_R80)
    ho_order_full = ha.order(pool, recs)
    assert len(ho_order_full) > 50
    for idx in ho_order_full:
        assert ha.suits(pool[idx])
        assert min(pool[idx]["size"][:2]) <= pa_pick.POOL_RULES["width"][1]

    # Smoke layout generation across pick / place / put_in / handover / sort on a slice of R96 pool
    subset = pool[:60] + [o for o in pool if min(o["size"][:2]) > 0.068][:40]
    fake_assets(tmp_path, subset)
    fake_receptacle_assets(tmp_path, recs)

    lay_pick = pal.Generator(tmp_path, pool=subset, wholebody=True).layout("g1d", 1900, 0)
    assert "wholebody" in lay_pick["Generalization"]
    lay_place = plal.Generator("g1d_place_anything", tmp_path, pool=subset, receptacles=recs, wholebody=True).layout(
        "g1d", 1901, 0
    )
    assert "wholebody" in lay_place["Generalization"]
    lay_put = plal.Generator("g1d_put_anything_in", tmp_path, pool=subset, receptacles=recs, wholebody=True).layout(
        "g1d", 1902, 0
    )
    assert "wholebody" in lay_put["Generalization"]
    ho_gen = hal.Generator(tmp_path, pool=subset, distractors=subset, receptacles=recs, wholebody=True)
    for k in range(10):
        lay_ho = ho_gen.layout("g1d", 1903, k)
        assert "wholebody" in lay_ho["Generalization"]
        tgt = next(e for es in lay_ho["Rigid"].values() for e in es if e["label"] == "target")
        assert min(tgt["physics"]["size"][:2]) <= pa_pick.POOL_RULES["width"][1] * 1.15 + 1e-6
    lay_sort = sal.Generator(tmp_path, pool=subset, receptacles=recs, wholebody=True).layout("g1d", 1904, 0)
    assert "wholebody" in lay_sort["Generalization"]


def test_affordance_side_grasp_fallback_for_side_only_and_wide_objects():
    """Side-grasp fallback relaxes max_approach_z to 0.15 when top-down is empty OR object is too wide for BBox,
    preserves strict top-down priority first, and keeps narrow objects with top-down grasps strictly top-down."""
    rot_top = Rotation.from_matrix(np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))
    rot_side = Rotation.from_matrix(np.column_stack([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))

    def _make_robot(obj_size, aff_data):
        robot = object.__new__(x_anything_wb.PickRobotWB)
        left_arm = SimpleNamespace(arm_key="left_arm", grip_key="left_gripper")
        right_arm = SimpleNamespace(arm_key="right_arm", grip_key="right_gripper")
        robot.arms = [left_arm, right_arm]
        robot.arm_for = lambda x: left_arm if x < 0 else right_arm
        robot.object = lambda label: (
            np.array([0.12, -0.38, 0.80]),
            Rotation.identity(),
            np.asarray(obj_size, dtype=float),
            0.75,
            0.75 + float(obj_size[2]),
        )
        robot.lm = SimpleNamespace(
            get_instance_pose=lambda idx, label: (np.array([0.12, -0.38, 0.80]), np.array([1.0, 0.0, 0.0, 0.0]))
        )
        robot.env = SimpleNamespace(cfg=SimpleNamespace(layout={"objects": []}))
        robot.grip_z = lambda bottom, top: max(top - 0.03, bottom + 0.029)
        robot.affordance_map = {"target": aff_data}
        robot.affordance_label_policies = {}
        robot.assets_root = None
        robot.planner = affordance_grasp.AffordancePlanner(gripper_type="dex1_1", max_approach_z=-0.35)
        return robot

    g_top = {
        "id": "g_top",
        "position": [0.0, 0.0, 0.03],
        "quaternion_wxyz": _quat_wxyz(rot_top),
        "width": 0.035,
        "part_tag": "rim",
        "score": 0.85,
        "verified": True,
        "sim_score": 0.85,
    }
    g_side = {
        "id": "g_side",
        "position": [0.0, -0.04, 0.01],
        "quaternion_wxyz": _quat_wxyz(rot_side),
        "width": 0.022,
        "part_tag": "handle",
        "score": 0.90,
        "verified": True,
        "sim_score": 0.90,
    }

    # 1. Side-only wide cup (87 mm): strict -0.35 yields 0 top-down -> relaxes to 0.15 and returns handle grasp
    aff_side_only = {"schema_version": 1, "asset_id": "cup_side", "grasps": {"dex1_1": [g_side]}}
    r1 = _make_robot([0.087, 0.095, 0.10], aff_side_only)
    c1 = r1.candidates("target", None, None, math.pi, None)
    assert any("aff:handle:g_side" in c[4] for c in c1)
    assert c1[0][4].startswith("aff:handle:g_side")
    assert r1.planner.max_approach_z == -0.35

    # 2. Wide mug (95 mm) with BOTH a rim top-down grasp AND a horizontal handle grasp:
    #    top-down rim comes FIRST, horizontal handle is appended AFTER top-down and BEFORE impossible BBox!
    aff_both = {"schema_version": 1, "asset_id": "mug_both", "grasps": {"dex1_1": [g_top, g_side]}}
    r2 = _make_robot([0.095, 0.110, 0.10], aff_both)
    c2 = r2.candidates("target", None, None, math.pi, None)
    aff_names = [c[4] for c in c2 if affordance_grasp._is_affordance_name(c[4])]
    assert aff_names[0].startswith("aff:rim:g_top")
    assert any("aff:handle:g_side" in n for n in aff_names[1:])
    assert len(aff_names) == len(set(aff_names))  # no duplicates
    assert r2.planner.max_approach_z == -0.35

    # 3. Narrow bottle (45 mm <= 70 mm) with a top-down grasp: stays strictly top-down (no side grasps injected)
    r3 = _make_robot([0.045, 0.055, 0.10], aff_both)
    c3 = r3.candidates("target", None, None, math.pi, None)
    aff_names3 = [c[4] for c in c3 if affordance_grasp._is_affordance_name(c[4])]
    assert len(aff_names3) >= 1
    assert all("g_top" in n for n in aff_names3)

    # 4. 16D AffordancePutRobot / AffordancePlaceRobot also enable side-grasp fallback
    assert affordance_grasp.make_affordance_place_robot_class("put").affordance_side_max_approach_z == 0.15
    assert affordance_grasp.make_affordance_place_robot_class("place").affordance_side_max_approach_z == 0.15


def test_sort_anything_wb_actions_reads_non_dict_mapping_saved_layout(monkeypatch: pytest.MonkeyPatch):
    """sort_anything_wb_actions must inspect Mapping (e.g. OmegaConf DictConfig) entries, not only plain dict."""
    from collections.abc import Mapping

    class _ReadOnlyMap(Mapping):
        def __init__(self, d):
            self._d = d

        def __getitem__(self, k):
            return self._d[k]

        def __iter__(self):
            return iter(self._d)

        def __len__(self):
            return len(self._d)

    poses = {"item_0": np.array([0.1, -0.25, 0.82]), "receptacle_0": np.array([-0.1, -0.30, 0.80])}
    lm = SimpleNamespace(
        saved_layouts=[
            _ReadOnlyMap(
                {
                    "Rigid": _ReadOnlyMap(
                        {"mug": [_ReadOnlyMap({"label": "item_0"})], "tray": [_ReadOnlyMap({"label": "receptacle_0"})]}
                    )
                }
            )
        ],
        get_instance_pose=lambda env_idx, label: (poses[label], np.array([1.0, 0.0, 0.0, 0.0])),
    )
    env = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=lm))
    captured = {}

    def _fake_adapt(env, *, target_y, target_z, table_top_z, max_pitch, comfort_reach_y):
        captured["target_y"] = target_y
        captured["target_z"] = target_z
        return {}
        yield  # pragma: no cover

    monkeypatch.setattr(x_anything_wb.wb, "adapt_body_to_scene", _fake_adapt)
    monkeypatch.setattr(x_anything_wb.sort_anything_demo, "sort_anything_actions", lambda *a, **kw: iter([]))
    list(x_anything_wb.sort_anything_wb_actions(env))
    assert captured["target_y"] == pytest.approx(-0.25)
    assert captured["target_z"] == pytest.approx(0.80)
