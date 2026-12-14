"""Unit & contract tests for Wave 6 Phase A:
- pick_anything_layouts.scale_range(obj, rules=...) parameterization for wider objects (>68 mm)
- place_anything.py Release #96 widened receptacle rules & semantic guards
- sharpa_x_anything.py upgraded receptacles default & SAff-95 high-fidelity commercial pool
"""

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import (  # noqa: E402
    handover_anything_layouts as hal,
    needed_assets,
    pick_anything_layouts as pal,
    place_anything_layouts as plal,
    sort_anything_layouts as sal,
    test_pick_anything_layouts as tpal,
)
from scripts.datagen.test_place_anything import POOL_Y, fake_receptacle_assets  # noqa: E402
from scripts.objects import (  # noqa: E402
    object_names,
    pick_anything as pa_pick,
    place_anything as pa_place,
    sharpa_x_anything as sxa,
)


def _write_asset(root, lib, cat, idx, size, mass, family, en_name, usd="object.usdz", source=None):
    folder = Path(root) / "Object" / lib / "Rigid" / cat / f"{idx:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"physics": {"size": list(size), "mass": mass}}
    if source is not None:
        meta["source"] = source
    (folder / "metadata.json").write_text(json.dumps(meta))
    (folder / "description.json").write_text(
        json.dumps(
            {
                "names": {
                    "category": {"en": family, "zh": "物体"},
                    "en": [en_name, f"plain {en_name}", f"plain {en_name} #{idx}"],
                    "zh": ["物体", "普通物体", f"普通物体{idx}"],
                }
            },
            ensure_ascii=False,
        )
    )
    if usd:
        (folder / usd).write_bytes(b"#usda 1.0\n")


class ScaleRangeParameterizationTests(unittest.TestCase):
    def test_wide_objects_preserve_scale_dr_under_saff95_rules(self):
        # 75 mm wide bottle: old POOL_RULES (width <= 68 mm) silently shrank to <= 0.9067
        wide_75 = dict(cat="obja_bottle", idx=1, family="bottle", name="bottle", size=[0.075, 0.075, 0.14], mass=0.22)
        lo_old, hi_old = pal.scale_range(wide_75)
        self.assertLess(hi_old, 0.91)
        lo_new, hi_new = pal.scale_range(wide_75, rules=sxa.SAFF95_SCALE_RULES)
        self.assertAlmostEqual(lo_new, pal.SCALE[0], places=6)
        self.assertAlmostEqual(hi_new, pal.SCALE[1], places=6)

        # 88 mm wide mug: old POOL_RULES had low (0.85) > high (0.773), stripping all scale DR
        wide_88 = dict(cat="obja_mug", idx=2, family="mug", name="mug", size=[0.088, 0.105, 0.11], mass=0.28)
        lo_old2, hi_old2 = pal.scale_range(wide_88)
        self.assertGreater(lo_old2, hi_old2)
        lo_new2, hi_new2 = pal.scale_range(wide_88, rules=sxa.SAFF95_SCALE_RULES)
        self.assertAlmostEqual(lo_new2, pal.SCALE[0], places=6)
        self.assertAlmostEqual(hi_new2, 0.095 / 0.088, places=5)
        self.assertGreater(hi_new2, 1.07)

        # Drawing scales with SAFF95_SCALE_RULES produces genuine >1.0 and <1.0 scales without shrinking to <=68 mm
        draw = pal.scaler(set(), rules=sxa.SAFF95_SCALE_RULES)
        rng = random.Random(20261130)
        draws = [draw(rng, wide_88) for _ in range(40)]
        self.assertTrue(any(s > 1.02 for s in draws))
        self.assertTrue(any(s < 0.95 for s in draws))
        for s in draws:
            self.assertLessEqual(wide_88["size"][0] * s, 0.095 + 1e-4)

    def test_scale_range_supports_sharpa_rules_tuple_mass_and_missing_mass(self):
        # Tuple mass=(min, max) clamps lower scale bound as well as upper scale bound
        light = dict(cat="obja_toy", idx=0, family="toy", name="toy", size=[0.04, 0.04, 0.04], mass=0.016)
        lo, hi = pal.scale_range(light, rules=sxa.SAFF95_RULES)
        self.assertAlmostEqual(lo, (0.015 / 0.016) ** (1 / 3), places=5)
        self.assertAlmostEqual(hi, pal.SCALE[1], places=6)

        # Missing or zero mass does not raise
        no_mass = dict(cat="obja_box", idx=0, family="box", name="box", size=[0.05, 0.05, 0.05], mass=None)
        lo_nm, hi_nm = pal.scale_range(no_mass, rules=sxa.SAFF95_SCALE_RULES)
        self.assertEqual((lo_nm, hi_nm), pal.SCALE)

        # Edge cases: load_scale_rules(None), half-open (None, hi)/(lo, None), tuple long=(min, max),
        # explicit width=None falling back to narrow, and scalar width upper bound
        self.assertIsNone(pal.load_scale_rules(None))
        wide_80 = dict(cat="obja_cup", idx=0, family="cup", name="cup", size=[0.080, 0.110, 0.10], mass=0.20)
        lo_ho, hi_ho = pal.scale_range(
            wide_80,
            rules={"width": None, "narrow": (None, 0.095), "height": (0.015, None), "long": (0.10, 0.24)},
        )
        self.assertAlmostEqual(lo_ho, 0.10 / 0.110, places=5)
        self.assertAlmostEqual(hi_ho, pal.SCALE[1], places=6)
        lo_sc, hi_sc = pal.scale_range(wide_80, rules={"width": 0.088})
        self.assertAlmostEqual(lo_sc, pal.SCALE[0], places=6)
        self.assertAlmostEqual(hi_sc, 0.088 / 0.080, places=5)

    def test_generators_forward_scale_rules_end_to_end(self):
        pool = [
            dict(
                cat=f"obja_wide_{i}",
                idx=0,
                family="bottle" if i < 4 else "toy",
                name="bottle" if i < 4 else "toy",
                size=[0.085, 0.090, 0.11],
                mass=0.20,
            )
            for i in range(8)
        ]
        ho_pool = [
            dict(
                cat=f"obja_long_{i}",
                idx=0,
                family="bottle" if i < 4 else "toy",
                name="bottle" if i < 4 else "toy",
                size=[0.082, 0.120, 0.08],
                mass=0.18,
                shift=0.035,
            )
            for i in range(6)
        ]
        # Support receptacles compact enough for 2-3 sort slots on the desk while fitting >95 mm scaled targets
        wide_rec = [
            dict(
                POOL_Y[0],
                size=[0.18, 0.18, 0.02],
                geometry={
                    "support": {
                        "region": {"center": [0.0, 0.0], "half": [0.085, 0.085], "radius": 0.085},
                        "floor": 0.01,
                        "rim": 0.01,
                        "top": 0.02,
                        "bottom": 0.0,
                    }
                },
            ),
            dict(
                POOL_Y[0],
                id="RoboDojo/Rigid/tray/00001",
                cat="tray",
                idx=1,
                size=[0.18, 0.18, 0.02],
                geometry={
                    "support": {
                        "region": {"center": [0.0, 0.0], "half": [0.085, 0.085], "radius": 0.085},
                        "floor": 0.01,
                        "rim": 0.01,
                        "top": 0.02,
                        "bottom": 0.0,
                    }
                },
            ),
            dict(
                POOL_Y[0],
                id="RoboDojo/Rigid/plate/00002",
                cat="plate",
                idx=2,
                family="plate",
                size=[0.18, 0.18, 0.02],
                geometry={
                    "support": {
                        "region": {"center": [0.0, 0.0], "half": [0.085, 0.085], "radius": 0.085},
                        "floor": 0.01,
                        "rim": 0.01,
                        "top": 0.02,
                        "bottom": 0.0,
                    }
                },
            ),
        ]
        en_tags = (
            "red",
            "blue",
            "green",
            "yellow",
            "white",
            "black",
            "brown",
            "orange",
            "gray",
            "pink",
            "teal",
            "gold",
            "beige",
            "navy",
        )
        zh_tags = ("红", "蓝", "绿", "黄", "白", "黑", "棕", "橙", "灰", "粉", "青", "金", "米", "藏青")
        synth_names = {
            f"Rigid/{o['cat']}/{o['idx']:05d}": {
                "category": {"en": o["family"], "zh": "瓶子" if o["family"] == "bottle" else "玩具"},
                "en": [o["name"], f"{en_tags[i]} {o['name']}", f"matte {en_tags[i]} {o['name']}"],
                "zh": [
                    "瓶子" if o["family"] == "bottle" else "玩具",
                    f"{zh_tags[i]}色物品",
                    f"哑光{zh_tags[i]}色物品",
                ],
            }
            for i, o in enumerate(pool + ho_pool)
        }
        for i, r in enumerate(wide_rec):
            synth_names[f"Rigid/{r['cat']}/{r['idx']:05d}"] = {
                "category": {"en": r["family"], "zh": "托盘"},
                "en": [r["family"], f"{en_tags[i]} {r['family']}", f"flat {en_tags[i]} {r['family']}"],
                "zh": ["托盘", f"{zh_tags[i]}色托盘", f"扁平{zh_tags[i]}色托盘"],
            }
        with tempfile.TemporaryDirectory() as tmp:
            tpal.fake_assets(tmp, pool + ho_pool)
            fake_receptacle_assets(tmp, wide_rec)
            gen_pick = pal.Generator(tmp, pool=pool, names={}, round_="test-saff", scale_rules=sxa.SAFF95_SCALE_RULES)
            scales = []
            for i in range(12):
                lay = gen_pick.layout("g1d", 3000, i)
                scales.extend(lay["Generalization"]["scale"].values())
            self.assertTrue(any(s > 1.02 for s in scales), f"expected pick scales > 1.02, got {scales}")

            # place / handover / sort generators all scale wide (>68 mm) targets > 1.0 under SAFF95_SCALE_RULES
            gen_place = plal.Generator(
                "g1d_place_anything",
                tmp,
                pool=pool,
                receptacles=wide_rec,
                names={},
                round_="g1d_place_anything-r96-test",
                scale_rules=sxa.SAFF95_SCALE_RULES,
            )
            place_scales = [gen_place.layout("g1d", 3001, i)["Generalization"]["scale"]["target"] for i in range(12)]
            self.assertTrue(any(s > 1.02 for s in place_scales), f"expected place target scales > 1.02, {place_scales}")

            gen_ho = hal.Generator(
                tmp,
                pool=ho_pool,
                distractors=ho_pool,
                receptacles=wide_rec,
                names={},
                round_="g1d_handover_anything-r96-test",
                scale_rules=sxa.SAFF95_SCALE_RULES,
            )
            ho_scales = [gen_ho.layout("g1d", 3002, i)["Generalization"]["scale"]["target"] for i in range(12)]
            self.assertTrue(any(s > 1.02 for s in ho_scales), f"expected handover target scales > 1.02, {ho_scales}")

            gen_sort = sal.Generator(
                tmp,
                pool=pool,
                receptacles=wide_rec,
                names=synth_names,
                round_="g1d_sort_anything-r1",
                scale_rules=sxa.SAFF95_SCALE_RULES,
            )
            sort_scales = []
            for i in range(12):
                lay = gen_sort.layout("g1d", 3003, i)
                sort_scales.extend(v for k, v in lay["Generalization"]["scale"].items() if k.startswith("item_"))
            self.assertTrue(any(s > 1.02 for s in sort_scales), f"expected sort item scales > 1.02, {sort_scales}")

            # handover_anything_layouts.main must NOT leak distractor pool's wider scale_rules onto Dex1-1 targets
            dex_ho_pool = Path(tmp) / "dex_ho.json"
            dex_ho_pool.write_text(
                json.dumps(
                    {
                        "rules": {"long": 0.10, "mass": 0.45},
                        "objects": [
                            dict(
                                cat=f"obja_dex_{i}",
                                idx=0,
                                family="bottle",
                                name="bottle",
                                size=[0.066, 0.120, 0.08],
                                mass=0.18,
                                shift=0.035,
                            )
                            for i in range(4)
                        ],
                    }
                )
            )
            saff_dist_pool = Path(tmp) / "saff_dist.json"
            saff_dist_pool.write_text(json.dumps({"scale_rules": sxa.SAFF95_SCALE_RULES, "objects": ho_pool}))
            wide_rec_path = Path(tmp) / "wide_rec.json"
            wide_rec_path.write_text(json.dumps({"receptacles": wide_rec}))
            tpal.fake_assets(tmp, json.loads(dex_ho_pool.read_text())["objects"])
            hal.main(
                [
                    "--assets",
                    tmp,
                    "--config",
                    "g1d",
                    "--folders",
                    "3010",
                    "3010",
                    "--units",
                    "1",
                    "--pool",
                    str(dex_ho_pool),
                    "--distractors-pool",
                    str(saff_dist_pool),
                    "--receptacles",
                    str(wide_rec_path),
                    "--round",
                    "g1d_handover_anything-r96-leak-test",
                ]
            )
            unit_dir = Path(tmp) / "Eval_Layout" / "RoboDojo" / "g1d" / "301050"
            for lay_path in sorted(unit_dir.glob("*.json"))[:20]:
                lay = json.loads(lay_path.read_text())
                tgt = next(e for es in lay["Rigid"].values() for e in es if e["label"] == "target")
                self.assertLessEqual(min(tgt["physics"]["size"][:2]), 0.068 + 1e-4)

            # load_scale_rules reads explicit scale_rules from SAff-95 pool and returns None for legacy pools
            self.assertEqual(pal.load_scale_rules(sxa.POOL_SAFF95), sxa.SAFF95_SCALE_RULES)
            self.assertIsNone(pal.load_scale_rules(pa_pick.POOL))
            self.assertIsNone(pal.load_scale_rules(pa_pick.POOL_R80))


class PlaceAnythingR96RulesTests(unittest.TestCase):
    def test_r96_widened_candidates_and_semantic_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Widened support: 26x36x5.5 cm cutting board + placemat (mat family)
            _write_asset(
                tmp, "RoboDojo", "palatial_cutting_board", 99, (0.26, 0.36, 0.055), 0.35, "cutting board", "board"
            )
            _write_asset(tmp, "RoboDojo", "obja_mat", 1, (0.25, 0.35, 0.01), 0.15, "mat", "placemat")
            # Widened containers: 23 cm tall pitcher & vase
            _write_asset(tmp, "Real2Sim", "water_pitcher", 1, (0.18, 0.11, 0.23), 0.35, "pitcher", "water pitcher")
            _write_asset(tmp, "RoboDojo", "palatial_vase", 2, (0.16, 0.16, 0.22), 0.40, "vase", "flower vase")
            # Exceeds even R96 widened bounds (40 cm long or 27 cm tall)
            _write_asset(tmp, "RoboDojo", "huge_tray", 0, (0.25, 0.40, 0.02), 0.40, "tray", "huge tray")
            _write_asset(tmp, "RoboDojo", "tall_vase", 0, (0.14, 0.14, 0.27), 0.40, "vase", "tall vase")
            # Semantic guards still enforced under R96 rules
            _write_asset(tmp, "RoboDojo", "obja_teapot", 1, (0.20, 0.15, 0.15), 0.30, "drinkware", "ceramic teapot")
            _write_asset(
                tmp,
                "RoboDojo",
                "bad_multi",
                0,
                (0.16, 0.16, 0.10),
                0.30,
                "bowl",
                "bowl",
                source={"physics_kind": "multi_body"},
            )

            c_r80 = {c["rel"]: c for c in pa_place.candidates(tmp, rules=pa_place.CANDIDATE_RULES)}
            c_r96 = {c["rel"]: c for c in pa_place.candidates(tmp, rules=pa_place.CANDIDATE_RULES_R96)}
            self.assertEqual(c_r80, {})  # none fit R80 narrow<=24, long<=32, h_sup<=5, h_con<=20, no mat/pitcher/vase
            self.assertTrue(c_r96["RoboDojo/Rigid/palatial_cutting_board/00099"]["sup"])
            self.assertTrue(c_r96["RoboDojo/Rigid/obja_mat/00001"]["sup"])
            self.assertTrue(c_r96["Real2Sim/Rigid/water_pitcher/00001"]["con"])
            self.assertTrue(c_r96["RoboDojo/Rigid/palatial_vase/00002"]["con"])
            self.assertNotIn("RoboDojo/Rigid/huge_tray/00000", c_r96)
            self.assertNotIn("RoboDojo/Rigid/tall_vase/00000", c_r96)
            self.assertNotIn("RoboDojo/Rigid/obja_teapot/00001", c_r96)
            self.assertNotIn("RoboDojo/Rigid/bad_multi/00000", c_r96)

    def test_committed_receptacles_r96_pool_contract_and_layouts(self):
        r80_doc = json.loads(pa_place.RECEPTACLES_R80.read_text())
        r96_doc = json.loads(pa_place.RECEPTACLES_R96.read_text())
        self.assertTrue(r96_doc["commercial_only"])
        self.assertEqual(r96_doc["release"], 96)
        self.assertEqual(r96_doc["round"], "r96")

        recs = r96_doc["receptacles"]
        r80_recs = r80_doc["receptacles"]
        # Frozen R80 pool (incl. R1 & R2) preserved verbatim
        self.assertEqual(recs[: len(r80_recs)], r80_recs)
        added = [r for r in recs if r.get("added_in") == "r96"]
        self.assertGreaterEqual(len(added), 120)

        self.assertGreaterEqual(len(pa_place.of_kind(recs, "support", "train")), 65)
        self.assertGreaterEqual(len(pa_place.of_kind(recs, "support", "eval")), 12)
        self.assertGreaterEqual(len(pa_place.of_kind(recs, "container", "train")), 350)
        self.assertGreaterEqual(len(pa_place.of_kind(recs, "container", "eval")), 60)

        names = object_names.load()
        seen_keys = set()
        for r in recs:
            key = (r["cat"], r["idx"])
            self.assertNotIn(key, seen_keys, key)
            seen_keys.add(key)
            self.assertFalse(r["cat"].startswith(pa_place.NONCOMMERCIAL), r["id"])
            self.assertNotIn("NC", r["license"].upper(), r["id"])
            self.assertIn(r["id"].split("/", 1)[1], names, r["id"])
            if "container" in r["kinds"]:
                self.assertTrue(pa_place._valid_container_geometry(r["geometry"]["container"], r["size"]), r["id"])

        # 100% of SAff-95 objects fit both R96 training supports and containers
        saff = sxa.load_pool(sxa.POOL_SAFF95)
        self.assertEqual(len(pa_place.x_order(saff, recs, "support")), len(saff))
        self.assertEqual(len(pa_place.x_order(saff, recs, "container")), len(saff))

        # Place / Put layout generation with SAff-95 + R96 receptacles + SAFF95_SCALE_RULES
        r96_only_ids = {r["id"] for r in added}
        with tempfile.TemporaryDirectory() as tmp:
            tpal.fake_assets(tmp, saff)
            fake_receptacle_assets(tmp, recs)
            for task in ("g1d_place_anything", "g1d_put_anything_in"):
                gen = plal.Generator(
                    task,
                    tmp,
                    pool=saff,
                    receptacles=recs,
                    names=names,
                    round_=f"{task}-saff95-r96-test",
                    wholebody=True,
                    scale_rules=sxa.SAFF95_SCALE_RULES,
                )
                seen_recs = set()
                for i in range(25):
                    lay = gen.layout("g1d", 3100, i)
                    seen_recs.add(lay["Generalization"]["receptacle"])
                self.assertTrue(seen_recs & r96_only_ids, f"{task} should draw from newly added R96 receptacles")

        needs = needed_assets.needed(
            env_cfg="g1d_sharpa_x_anything_wb",
            task="g1d_put_anything_in",
            pools=[sxa.POOL_SAFF95, pa_place.RECEPTACLES_R96],
        )
        self.assertTrue(any("palatial_colander" in line for line in needs))
        self.assertTrue(any("water_pitcher" in line for line in needs))

    def test_detect_symmetry_dense_narrow_mesh_uses_o_n_log_n_ckdtree(self):
        import numpy as np

        from scripts.objects import affordance as aff

        # 12,000-vertex thin bar with <80% angular sector coverage (triggers discrete vertex symmetry fallback);
        # previously allocated N x N x 3 x 8 bytes (~3.5 GB for 12k, >1 TB for 205k headset) and OOM-killed.
        xs = np.linspace(-0.10, 0.10, 200)
        ys = np.linspace(-0.006, 0.006, 15)
        zs = np.linspace(0.0, 0.02, 4)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        self.assertEqual(len(verts), 12000)
        sym = aff.detect_symmetry(verts)
        self.assertEqual(sym["z_axis"], "discrete")
        self.assertEqual(sym["fold"], 2)

        # Non-finite vertices must return {"z_axis": "none", "fold": 1} instead of crashing cKDTree
        bad_xy = np.array([[0.0, 0.0], [float("nan"), 0.0], [0.1, 0.0], [-0.1, 0.0]])
        bad_z = np.array([0.0, 0.0, 0.0, 0.0])
        self.assertEqual(aff._detect_discrete_vertex_symmetry(bad_xy, bad_z), {"z_axis": "none", "fold": 1})


class SharpaSAff95PoolTests(unittest.TestCase):
    def test_scan_saff95_filters_multi_body_unvalidated_noncommercial_and_sand3d_simready(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Valid wider 88 mm mug (power_cylindrical)
            _write_asset(tmp, "RoboDojo", "obja_mug", 1, (0.088, 0.11, 0.10), 0.25, "mug", "coffee mug")
            # Valid thin elongated tool (tripod_pinch)
            _write_asset(tmp, "RoboDojo", "obja_tool", 1, (0.025, 0.19, 0.020), 0.09, "tool", "wrench")
            # Valid spherical compact 82 mm ball/bowl (power_spherical, h < 55 mm)
            _write_asset(tmp, "RoboDojo", "obja_ball", 1, (0.082, 0.082, 0.048), 0.12, "toy", "round disc")
            # Sand3D-SimReady duplicate -> excluded when dedup_sand3d_simready=True, kept when False
            _write_asset(
                tmp,
                "RoboDojo",
                "sand3d_cup",
                0,
                (0.06, 0.06, 0.09),
                0.15,
                "cup",
                "cup",
                source={"dataset": sxa.SAND3D_SIMREADY_DATASET},
            )
            # Sand3D-Articraft -> kept even with dedup_sand3d_simready=True
            _write_asset(
                tmp,
                "RoboDojo",
                "sand3d_art",
                0,
                (0.06, 0.06, 0.09),
                0.15,
                "toy",
                "figurine",
                source={"dataset": "Sandflow/sand3d-articraft"},
            )
            # Excluded cases: multi_body, runtime_validated=False, noncommercial, overweight, too wide
            _write_asset(
                tmp,
                "RoboDojo",
                "bad_mb",
                0,
                (0.06, 0.06, 0.09),
                0.15,
                "cup",
                "cup",
                source={"physics_kind": "multi_body"},
            )
            _write_asset(
                tmp,
                "RoboDojo",
                "bad_rv",
                0,
                (0.06, 0.06, 0.09),
                0.15,
                "cup",
                "cup",
                source={"runtime_validated": False},
            )
            _write_asset(tmp, "RoboDojo", "geniesim_cup", 0, (0.06, 0.06, 0.09), 0.15, "cup", "cup")
            _write_asset(tmp, "RoboDojo", "heavy_mug", 0, (0.06, 0.06, 0.09), 0.55, "mug", "mug")
            _write_asset(tmp, "RoboDojo", "too_wide", 0, (0.105, 0.12, 0.10), 0.25, "box", "box")

            default_no_s3d = {o["cat"]: o for o in sxa.scan_saff95(tmp)}
            dedup = {o["cat"]: o for o in sxa.scan_saff95(tmp, dedup_sand3d_simready=True, exclude_sand3d=False)}
            full = {o["cat"]: o for o in sxa.scan_saff95(tmp, dedup_sand3d_simready=False, exclude_sand3d=False)}
            self.assertEqual(set(default_no_s3d), {"obja_mug", "obja_tool", "obja_ball"})
            self.assertEqual(set(dedup), {"obja_mug", "obja_tool", "obja_ball", "sand3d_art"})
            self.assertEqual(dedup["obja_mug"]["primitive"], "power_cylindrical")
            self.assertEqual(dedup["obja_tool"]["primitive"], "tripod_pinch")
            self.assertEqual(dedup["obja_ball"]["primitive"], "power_spherical")
            self.assertIn("sand3d_cup", full)
            self.assertNotIn("sand3d_cup", dedup)

    def test_committed_saff95_pool_contract(self):
        doc = json.loads(sxa.POOL_SAFF95.read_text())
        self.assertTrue(doc["commercial_only"])
        self.assertTrue(doc["dedup_sand3d_simready"])
        self.assertEqual(doc["release"], 96)
        self.assertEqual(doc["receptacles"], pa_place.RECEPTACLES_R96.name)
        self.assertEqual(doc["scale_rules"], sxa.SAFF95_SCALE_RULES)

        pool = sxa.load_pool(sxa.POOL_SAFF95)
        self.assertEqual(len(pool), doc["count"])
        self.assertGreaterEqual(len(pool), 1500)
        self.assertEqual({o["primitive"] for o in pool}, set(sxa.SAFF95_PRIMITIVES))

        names = object_names.load()
        seen = set()
        wider_count = 0
        for o in pool:
            key = (o["cat"], o["idx"])
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertFalse(o["cat"].startswith(pa_pick.NONCOMMERCIAL), o["cat"])
            self.assertNotIn(o["cat"], pa_pick.excluded(None))
            self.assertNotIn(f"{o['cat']}/{o['idx']:05d}", pa_pick.excluded(None))
            self.assertEqual(sxa.select_primitive_saff95(o["size"], o["mass"]), o["primitive"])
            self.assertIn(f"Rigid/{o['cat']}/{o['idx']:05d}", names)
            if min(o["size"][:2]) > 0.068:
                wider_count += 1
        self.assertGreater(wider_count, 400)
        self.assertEqual(names["Rigid/dex_cup_lid/00000"]["en"][-1], "blue cup lid with a knob")
        self.assertEqual(names["Rigid/dex_cup_lid/00000"]["zh"][-1], "带提钮的蓝色杯盖")

        # Verify ALL committed pools contain zero untextured Sand3D entries
        from scripts.objects import handover_anything as ho

        obj_dir = ROOT / "scripts/objects"
        for pool_path in (
            pa_pick.POOL,
            pa_pick.POOL_R80,
            pa_pick.POOL_AFFORDANCE_R96,
            ho.POOL,
            ho.POOL_R80,
            sxa.POOL,
            sxa.POOL_R80,
            sxa.POOL_SAFF95,
            obj_dir / "sharpa_x_anything_pool_saff95_verified.json",
            obj_dir / "wuji_x_anything_pool_saff95_verified.json",
            obj_dir / "wuji_handover_pool_saff95_verified.json",
            pa_place.RECEPTACLES,
            pa_place.RECEPTACLES_R2,
            pa_place.RECEPTACLES_R80,
            pa_place.RECEPTACLES_R96,
        ):
            pdoc = json.loads(pool_path.read_text())
            entries = pdoc.get("objects", pdoc.get("receptacles", []))
            for item in entries:
                cat = item.get("cat") or ""
                self.assertFalse(cat.startswith("sand3d_"), f"{pool_path.name} still contains sand3d entry {cat}")

        needs = needed_assets.needed(
            env_cfg="g1d_sharpa_x_anything_wb",
            task="g1d_pick_anything",
            pools=[sxa.POOL_SAFF95],
        )
        self.assertTrue(any("simready_" in line for line in needs))
        self.assertTrue(any("obja_" in line for line in needs))


if __name__ == "__main__":
    unittest.main()
