"""Unit and regression tests for g1d_blocks@v2.0 generator and check_firewall_audit()."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.g1d import (
    g1d_blocks_layouts as v1,  # noqa: E402
    g1d_blocks_v2_layouts as v2,  # noqa: E402
)
from scripts.scenes import appearance  # noqa: E402


# ------------------------------------------------------------------ 1. Seed Domain Hard Lock
class TestSeedDomainIsolation:
    @pytest.mark.parametrize("seed", [2200, 2201, 2250, 2299])
    def test_v2_accepts_2200_to_2299(self, seed: int):
        assert v2.validate_seed_domain("bench_v2", seed) == "eval_v2_private"

    @pytest.mark.parametrize("bad_seed", [0, 1000, 1999, 2000, 2099, 2100, 2199, 2300, 2899, 2900, 2999, 3000])
    def test_v2_rejects_outside_2200_to_2299(self, bad_seed: int):
        with pytest.raises(ValueError, match="Firewall violation"):
            v2.validate_seed_domain("bench_v2", bad_seed)
        with pytest.raises(ValueError, match="Firewall violation"):
            v2.generate_bench_v2(["g1d_place_block_on_mark"], seed=bad_seed)

    @pytest.mark.parametrize("good_train", [1000, 1500, 1999, 2100, 2199, 3000, 9999])
    def test_train_allowed_ranges(self, good_train: int):
        assert v2.validate_seed_domain("train", good_train) == "train"
        assert v2.validate_seed_domain("recipe", good_train) == "train"
        assert v2.validate_seed_domain("frontier", good_train) == "train"

    @pytest.mark.parametrize("reserved_eval", [2000, 2050, 2099, 2200, 2250, 2299, 2900, 2950, 2999])
    def test_train_rejects_eval_ranges(self, reserved_eval: int):
        with pytest.raises(ValueError, match="Firewall violation"):
            v2.validate_seed_domain("train", reserved_eval)

    def test_v1_and_shadow_seed_ranges(self):
        assert v2.validate_seed_domain("v1", 2000) == "eval_anchor"
        assert v2.validate_seed_domain("v1", 2099) == "eval_anchor"
        with pytest.raises(ValueError):
            v2.validate_seed_domain("v1", 2200)

        assert v2.validate_seed_domain("shadow", 2900) == "eval_shadow_private"
        assert v2.validate_seed_domain("shadow", 2999) == "eval_shadow_private"
        with pytest.raises(ValueError):
            v2.validate_seed_domain("shadow", 2200)

    def test_isolated_output_dir_rejects_training_paths(self, tmp_path: Path):
        with pytest.raises(ValueError, match="training path"):
            v2._validate_isolated_out_dir(tmp_path / "ofw-datasets" / "v2")

        train_dir = tmp_path / "existing_train"
        train_dir.mkdir()
        (train_dir / "split.json").write_text(json.dumps({"split": "train", "seed": 2100}), encoding="utf-8")
        with pytest.raises(ValueError, match="split='train'"):
            v2._validate_isolated_out_dir(train_dir)


# ------------------------------------------------------------------ 2. v1 / shadow Byte-Level Zero Regression
class TestV1ShadowZeroRegression:
    def test_v1_and_shadow_deterministic_byte_identical(self):
        sample_tasks = ["g1d_place_block_on_mark", "g1d_build_block_tower", "g1d_build_block_pattern"]
        v1_a, m1_a = v1.generate_bench(
            sample_tasks, seed=2000, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=1
        )
        v1_b, m1_b = v1.generate_bench(
            sample_tasks, seed=2000, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=1
        )
        assert json.dumps(v1_a, sort_keys=True) == json.dumps(v1_b, sort_keys=True)
        assert json.dumps(m1_a, sort_keys=True) == json.dumps(m1_b, sort_keys=True)

        sh_a, ms_a = v1.generate_bench(
            sample_tasks, seed=2900, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=0, shadow=True
        )
        sh_b, ms_b = v1.generate_bench(
            sample_tasks, seed=2900, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=0, shadow=True
        )
        assert json.dumps(sh_a, sort_keys=True) == json.dumps(sh_b, sort_keys=True)
        assert json.dumps(ms_a, sort_keys=True) == json.dumps(ms_b, sort_keys=True)
        # Ensure v1 and shadow share zero layout hashes
        h_v1 = {v2.layout_core_hash(lay) for _, _, lay in v1_a}
        h_sh = {v2.layout_core_hash(lay) for _, _, lay in sh_a}
        assert h_v1.isdisjoint(h_sh)


@pytest.fixture(scope="module")
def full_v2():
    return v2.generate_bench_v2(v1.ALL_TASKS, seed=2200)


@pytest.fixture(scope="module")
def clean_four_tracks():
    tasks = [
        "g1d_place_block_on_mark",
        "g1d_pick_named_block",
        "g1d_sort_blocks_by_color",
        "g1d_build_block_tower",
        "g1d_copy_block_row_by_card",
        "g1d_build_block_pattern",
    ]
    train_items = v1.generate_train(tasks, count_per_task=4, seed=2100)
    v1_items, _ = v1.generate_bench(tasks, seed=2000, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=1)
    v2_items, _ = v2.generate_bench_v2(
        tasks,
        seed=2200,
        bench_counts={"G1_stress": 2, "G2_stress": 2, "G2.5a": 5, "G2.5b": 3, "G3_stress": 2, "recovery": 1},
    )
    shadow_items, _ = v1.generate_bench(
        tasks, seed=2900, bench_counts={"G0": 2, "G1": 2, "G2": 2, "G3": 2}, diag_count=0, shadow=True
    )
    return {
        "train": [lay for _, _, lay in train_items],
        "v1": [lay for _, _, lay in v1_items],
        "v2": [lay for _, _, lay in v2_items],
        "shadow": [lay for _, _, lay in shadow_items],
    }


# ------------------------------------------------------------------ 3. v2 Full 13 Tasks & Gradient Distribution
class TestV2GeneratorFullScale:
    def test_full_975_scale_and_13_tasks(self, full_v2):
        items, manifest = full_v2
        assert len(v1.ALL_TASKS) == 13
        assert len(items) == 975
        assert manifest["benchmark"] == "g1d_blocks@v2.0"
        assert manifest["split"] == "eval_v2_private"
        assert manifest["seed"] == 2200
        assert manifest["total_layouts"] == 975
        assert manifest["scored_layouts"] == 845
        assert manifest["unscored_layouts"] == 130
        assert set(manifest["tasks"]) == set(v1.ALL_TASKS)

        # Verify per-subset counts across all 13 tasks
        by_set: dict[str, int] = {}
        for _, _, lay in items:
            s = lay["Generalization"]["set"]
            by_set[s] = by_set.get(s, 0) + 1
        assert by_set == {
            "G1_stress": 130,
            "G2_stress": 130,
            "G2.5a": 260,
            "G2.5b": 195,
            "G3_stress": 130,
            "recovery": 130,
        }

    def test_g25a_and_g25b_coupling_and_frontier_invariants(self, full_v2):
        items, _ = full_v2
        seen_pairs: set[tuple[str, ...]] = set()
        seen_triplets: set[tuple[str, ...]] = set()
        for _, _, lay in items:
            gen = lay["Generalization"]
            s = gen["set"]
            lvls = gen["levels"]
            l3_axes = sorted(d for d, v in lvls.items() if v == 3)
            l2_axes = sorted(d for d, v in lvls.items() if v == 2)
            if s == "G2.5a":
                assert len(l3_axes) == 2
                assert len(l2_axes) == 3
                assert sorted(gen["frontier_axes"]) == l2_axes
                seen_pairs.add(tuple(l3_axes))
            elif s == "G2.5b":
                assert len(l3_axes) == 3
                assert len(l2_axes) == 2
                assert sorted(gen["frontier_axes"]) == l2_axes
                seen_triplets.add(tuple(l3_axes))
            elif s == "G3_stress":
                assert len(l3_axes) == 5
            elif s == "G1_stress":
                assert all(v == 1 for v in lvls.values())
            elif s in ("G2_stress", "recovery"):
                assert all(v == 2 for v in lvls.values())

        assert seen_pairs == {tuple(sorted(p)) for p in v2.G25A_PAIRS}
        assert seen_triplets == {tuple(sorted(t)) for t in v2.G25B_TRIPLETS}

    def test_optional_g0_in_full_gradient(self):
        items, manifest = v2.generate_bench_v2(
            ["g1d_place_block_on_mark"],
            seed=2205,
            bench_counts={
                "G0": 2,
                "G1_stress": 1,
                "G2_stress": 1,
                "G2.5a": 5,
                "G2.5b": 3,
                "G3_stress": 1,
                "recovery": 1,
            },
        )
        assert len(items) == 14
        g0_items = [lay for _, _, lay in items if lay["Generalization"]["set"] == "G0"]
        assert len(g0_items) == 2
        for lay in g0_items:
            assert all(v == 0 for v in lay["Generalization"]["levels"].values())
        assert any(s["id"] == "G0" and s["scored"] for s in manifest["subsets"])

    def test_v2_deterministic_reproducibility(self):
        tasks = ["g1d_place_block_on_mark", "g1d_build_block_tower", "g1d_assemble_block_arch"]
        counts = {"G1_stress": 2, "G2_stress": 2, "G2.5a": 5, "G2.5b": 3, "G3_stress": 2, "recovery": 2}
        a, ma = v2.generate_bench_v2(tasks, seed=2210, bench_counts=counts)
        b, mb = v2.generate_bench_v2(tasks, seed=2210, bench_counts=counts)
        assert (
            hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
            == hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
        )
        assert ma == mb

    def test_zero_modeling_stress_upgrades_present_and_valid(self, full_v2):
        items, _ = full_v2
        reflective_hits = 0
        oblique_light_hits = 0
        eccentric_com_hits = 0
        light_mass_hits = 0
        heavy_mass_hits = 0
        non_uniform_scale_hits = 0
        relative_lang_hits = 0
        negation_lang_hits = 0
        reversed_lang_hits = 0
        code_switch_or_clause_hits = 0
        asym_wrist_hits = 0
        targeted_cam_hits = 0
        cross_midline_hits = 0
        corridor_hits = 0
        recovery_hits = 0

        for _, _, lay in items:
            gen = lay["Generalization"]
            s = gen["set"]
            lvls = gen["levels"]

            # Visual & clutter
            vis = gen["visual"]
            if lvls["visual"] == 3:
                if vis.get("reflective_tabletop"):
                    reflective_hits += 1
                if vis.get("oblique_hard_lights", 0) >= 1:
                    oblique_light_hits += 1
            if s != "G0":
                assert vis["clutter"]["total_distractors"] >= 2

            # Physics
            obj = gen["object"]
            if obj.get("eccentric_com_blocks"):
                eccentric_com_hits += 1
            if obj.get("non_uniform_scale"):
                non_uniform_scale_hits += 1
            for es in (lay.get("Rigid") or {}).values():
                for e in es:
                    if e["category"].startswith("wood_block_"):
                        m = e["physics"]["mass"]
                        if 0.015 <= m <= 0.022:
                            light_mass_hits += 1
                        elif 0.085 <= m <= 0.140:
                            heavy_mass_hits += 1
                        if gen["task"] == "g1d_build_block_pattern":
                            assert e["scale"] == [1.0, 1.0, 1.0]

            # Language
            lang_meta = gen["language"]
            assert lang_meta["template_id"] in v2.V2_TEMPLATE_IDS
            assert lang_meta["template_id"] not in v1.TRAIN_TEMPLATE_IDS
            assert lang_meta["template_id"] not in v1.EVAL_TEMPLATE_IDS
            if lang_meta["style"] == "relative":
                relative_lang_hits += 1
            elif lang_meta["style"] == "negation":
                negation_lang_hits += 1
            elif lang_meta["style"] == "reversed":
                reversed_lang_hits += 1
            if lang_meta["code_switched"] or lang_meta["distractor_clause"]:
                code_switch_or_clause_hits += 1

            # Camera
            cam = gen["camera"]
            if cam.get("asymmetric_wrist") in ("cam_left_wrist", "cam_right_wrist"):
                asym_wrist_hits += 1
                active = cam["asymmetric_wrist"]
                inactive = "cam_right_wrist" if active == "cam_left_wrist" else "cam_left_wrist"
                assert lay["Camera"][inactive] == {"pos": [0.0, 0.0, 0.0], "ori": [0.0, 0.0, 0.0]}
                assert any(v != 0.0 for v in lay["Camera"][active]["pos"])
            if cam.get("targeted_cameras"):
                targeted_cam_hits += 1
                assert lay["Imaging"]["cameras"] == cam["targeted_cameras"]

            # Spatial
            sp = gen["spatial"]
            assert lay["Room"]["table_height"] >= v2.MIN_REACHABLE_TABLE_Z - 1e-6
            if lvls["spatial"] == 3:
                assert 0.785 <= lay["Room"]["table_height"] <= 0.810
            if sp.get("cross_midline"):
                cross_midline_hits += 1
            if sp.get("corridor_obstacles", 0) > 0:
                corridor_hits += 1

            # Recovery
            if s == "recovery":
                assert gen["recovery"] is not None
                assert gen["recovery"]["blocker_label"] == "recovery_blocker_0"
                recovery_hits += 1

        assert reflective_hits > 0
        assert oblique_light_hits > 0
        assert eccentric_com_hits > 0
        assert light_mass_hits > 0 and heavy_mass_hits > 0
        assert non_uniform_scale_hits > 0
        assert relative_lang_hits > 0
        assert negation_lang_hits > 0
        assert reversed_lang_hits > 0
        assert code_switch_or_clause_hits > 0
        assert asym_wrist_hits > 0
        assert targeted_cam_hits > 0
        assert cross_midline_hits > 0
        assert corridor_hits > 0
        assert recovery_hits == 130

    def test_zero_3d_obb_overlaps_z_clearance_and_com_principal_axis(self, full_v2):
        items, _ = full_v2

        def _obb_corners_2d(pos, quat_wxyz, size):
            w, x, y, z = quat_wxyz
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            c, s = math.cos(yaw), math.sin(yaw)
            hx, hy = size[0] / 2.0, size[1] / 2.0
            pts = [
                (pos[0] + c * (sx * hx) - s * (sy * hy), pos[1] + s * (sx * hx) + c * (sy * hy))
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
            return pts, (c, s)

        def _sat_overlap_2d(p1, q1, s1, p2, q2, s2) -> bool:
            pts1, (c1, sn1) = _obb_corners_2d(p1, q1, s1)
            pts2, (c2, sn2) = _obb_corners_2d(p2, q2, s2)
            for ax, ay in ((c1, sn1), (-sn1, c1), (c2, sn2), (-sn2, c2)):
                proj1 = [px * ax + py * ay for px, py in pts1]
                proj2 = [px * ax + py * ay for px, py in pts2]
                if max(proj1) <= min(proj2) or max(proj2) <= min(proj1):
                    return False
            return True

        overlaps = []
        z_pens = []
        bad_com = []
        cylinder_com_z_hits = 0

        for _, fname, lay in items:
            gen = lay["Generalization"]
            task = gen["task"]
            table_z = float(lay["Room"].get("table_height", v1.BASE_TABLE_Z))
            rigids = [(cat, e) for cat, es in (lay.get("Rigid") or {}).items() for e in es]
            for cat, e in rigids:
                phys = e.get("physics") or {}
                sz = phys.get("size") or v1._fallback_size(cat)
                z_bot = float(e["default_pos"][2]) - float(sz[2]) / 2.0
                if e.get("label") == "recovery_blocker_0":
                    in_tray = (gen.get("recovery") or {}).get("obstructed_zone") in ("tray", "box_0", "box_1")
                    floor_z = table_z + (0.008 if in_tray else 0.0)
                    if z_bot < floor_z + 0.0005:
                        z_pens.append((task, fname, round(z_bot - floor_z, 5)))
                elif cat.startswith("wood_block_"):
                    if z_bot < table_z + 0.0005:
                        z_pens.append((task, fname, e.get("label"), round(z_bot - table_z, 5)))
                if "center_of_mass" in phys:
                    com = phys["center_of_mass"]
                    long_axis = max(range(3), key=lambda a: float(sz[a]))
                    if com[long_axis] == 0.0 or any(com[a] != 0.0 for a in range(3) if a != long_axis):
                        bad_com.append((task, fname, cat, sz, com))
                    elif cat == "wood_block_cylinder" and long_axis == 2:
                        cylinder_com_z_hits += 1

            for i in range(len(rigids)):
                c1, e1 = rigids[i]
                p1, q1 = e1["default_pos"], e1["default_ori"]
                s1 = (e1.get("physics") or {}).get("size") or v1._fallback_size(c1)
                for j in range(i + 1, len(rigids)):
                    c2, e2 = rigids[j]
                    cats = {c1, c2}
                    if any("card" in c or "mark" in c for c in cats):
                        continue
                    labels = {e1.get("label"), e2.get("label")}
                    if "recovery_blocker_0" in labels and any("tray" in c or "box" in c for c in cats):
                        continue
                    p2, q2 = e2["default_pos"], e2["default_ori"]
                    s2 = (e2.get("physics") or {}).get("size") or v1._fallback_size(c2)
                    if abs(p1[2] - p2[2]) < (s1[2] + s2[2]) / 2.0 - 0.0005:
                        if _sat_overlap_2d(p1, q1, s1, p2, q2, s2):
                            overlaps.append((task, gen["set"], fname, e1.get("label"), e2.get("label")))

        assert overlaps == [], f"Found {len(overlaps)} 3D OBB overlaps, e.g. {overlaps[:5]}"
        assert z_pens == [], f"Found {len(z_pens)} Z floor penetrations, e.g. {z_pens[:5]}"
        assert bad_com == [], f"Found {len(bad_com)} misaligned CoM vectors, e.g. {bad_com[:5]}"
        assert cylinder_com_z_hits > 0

    def test_v2_zh_language_generation(self):
        items, _ = v2.generate_bench_v2(
            ["g1d_place_block_on_mark", "g1d_build_block_tower"],
            seed=2202,
            lang="zh",
            bench_counts={"G1_stress": 1, "G2_stress": 2, "G2.5a": 0, "G2.5b": 0, "G3_stress": 1, "recovery": 0},
        )
        assert len(items) == 8
        for _, _, lay in items:
            assert lay["Instruction"] == lay["Generalization"]["language"]["zh"]
            assert any("\u4e00" <= ch <= "\u9fff" for ch in lay["Instruction"])


# ------------------------------------------------------------------ 4. check_firewall_audit() Positive & Negative Cases
class TestFirewallAudit:
    def test_clean_four_track_audit_passes(self, clean_four_tracks):
        report = v2.check_firewall_audit(
            train_layouts=clean_four_tracks["train"],
            v1_layouts=clean_four_tracks["v1"],
            v2_layouts=clean_four_tracks["v2"],
            shadow_layouts=clean_four_tracks["shadow"],
            seeds={"train": [2100], "v1": [2000], "v2": [2200], "shadow": [2900]},
        )
        assert report["passed"], f"Unexpected firewall violations: {report['violations']}"
        assert all(report["checks"].values())
        assert report["violations"] == []

    def test_detects_seed_domain_leakage(self, clean_four_tracks):
        report = v2.check_firewall_audit(
            train_layouts=clean_four_tracks["train"],
            v2_layouts=clean_four_tracks["v2"],
            seeds={"train": [2200], "v2": [2000]},
        )
        assert not report["passed"]
        assert not report["checks"]["seed_domain_isolation"]
        assert len(report["violations"]) >= 2

    def test_detects_cross_set_hash_collision(self, clean_four_tracks):
        leaked_train = list(clean_four_tracks["train"]) + [copy.deepcopy(clean_four_tracks["v2"][0])]
        # Even if metadata is stripped/forged to look like train, core SHA-256 catches it!
        leaked_train[-1]["Generalization"]["levels"] = {d: 1 for d in v1.DIMS}
        leaked_train[-1]["Generalization"]["visual"]["scene"] = "blocks_studio"
        leaked_train[-1]["Generalization"]["visual"]["materials"] = {}
        leaked_train[-1]["Generalization"]["object"]["actual_paints"] = [1]
        leaked_train[-1]["Generalization"]["language"]["template_id"] = "mark_t0"
        report = v2.check_firewall_audit(
            train_layouts=leaked_train,
            v2_layouts=clean_four_tracks["v2"],
        )
        assert not report["passed"]
        assert not report["checks"]["cross_set_hash_disjointness"]
        assert any("hash collision between train and v2" in m for m in report["violations"])

    def test_detects_train_l3_scene_and_level_leakage(self, clean_four_tracks):
        bad_train = [copy.deepcopy(clean_four_tracks["train"][0])]
        bad_train[0]["Generalization"]["levels"]["visual"] = 3
        bad_train[0]["Generalization"]["visual"]["scene"] = "blocks_studio_alt"
        bad_train[0]["Generalization"]["language"]["template_id"] = next(iter(v2.V2_TEMPLATE_IDS))
        report = v2.check_firewall_audit(
            train_layouts=bad_train,
            v2_layouts=clean_four_tracks["v2"],
        )
        assert not report["passed"]
        assert not report["checks"]["ood_l3_disjointness"]
        assert any("leaks L3 level" in m for m in report["violations"])
        assert any("held-out eval template" in m for m in report["violations"])

    def test_detects_company_scene_texture_leakage(self, clean_four_tracks):
        lib = json.loads(appearance.LIBRARY.read_text(encoding="utf-8"))
        company_mat = next((m["id"] for m in lib if m.get("category") == "scene"), None)
        if company_mat is None:
            pytest.skip("No category=='scene' material in library.json")
        bad_lay = copy.deepcopy(clean_four_tracks["v2"][0])
        bad_lay["Generalization"]["visual"]["materials"]["tabletop"] = company_mat
        report = v2.check_firewall_audit(v2_layouts=[bad_lay])
        assert not report["passed"]
        assert not report["checks"]["zero_company_textures"]

    def test_detects_runtime_schema_and_reachability_violations(self, clean_four_tracks):
        bad_lay = copy.deepcopy(clean_four_tracks["v2"][0])
        bad_lay["Lights"] = {}
        bad_lay["Imaging"] = {"noise_std": 0.01}
        bad_lay["Room"]["table_height"] = 0.69
        report = v2.check_firewall_audit(v2_layouts=[bad_lay])
        assert not report["passed"]
        assert not report["checks"]["runtime_schema_and_reachability"]
        assert any("Lights" in m for m in report["violations"])
        assert any("deprecated keys" in m for m in report["violations"])
        assert any("reachability floor" in m for m in report["violations"])

    def test_cli_generate_and_audit_end_to_end(self, tmp_path: Path):
        v2_dir = tmp_path / "eval_private" / "v2"
        rc = v2.main(
            [
                "generate",
                "--tasks",
                "g1d_place_block_on_mark",
                "g1d_build_block_tower",
                "--out",
                str(v2_dir),
                "--seed",
                "2201",
            ]
        )
        assert rc == 0
        assert (v2_dir / "manifest_seed2201.json").is_file()
        split_files = list(v2_dir.rglob("split.json"))
        assert len(split_files) >= 1
        assert json.loads(split_files[0].read_text(encoding="utf-8"))["split"] == "eval_v2_private"

        # Clean audit CLI -> exit 0
        audit_json = tmp_path / "audit_report.json"
        rc_aud = v2.main(["audit", "--v2-dir", str(v2_dir), "--json-out", str(audit_json)])
        assert rc_aud == 0
        assert json.loads(audit_json.read_text(encoding="utf-8"))["passed"] is True

        # Contaminated audit CLI (duplicate v2 dir as train dir -> seed + hash + L3 violations) -> exit 1
        rc_bad = v2.main(["audit", "--train-dir", str(v2_dir), "--v2-dir", str(v2_dir)])
        assert rc_bad == 1
