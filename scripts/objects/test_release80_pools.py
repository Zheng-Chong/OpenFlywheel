"""Unit tests for Release #80 commercial asset pool expansion (Pick 16D/19D + Sharpa 61D)."""

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.global_configs import OBJECT_LIBRARIES  # noqa: E402
from scripts.datagen import (  # noqa: E402
    needed_assets,
    pick_anything_layouts as pal,
    test_pick_anything_layouts as tpal,
)
from scripts.objects import (  # noqa: E402
    pick_anything as pa_pick,
    place_anything as pa_place,
    sharpa_x_anything as sxa,
)


def _write_fake_obj(
    root,
    lib,
    cat,
    idx,
    size=(0.04, 0.05, 0.08),
    mass=0.12,
    family="bottle",
    name="bottle",
    usd="object.usd",
):
    folder = Path(root) / "Object" / lib / "Rigid" / cat / f"{idx:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").write_text(json.dumps({"physics": {"size": list(size), "mass": mass}}))
    (folder / "description.json").write_text(
        json.dumps(
            {
                "names": {
                    "category": {"en": family, "zh": "瓶子"},
                    "en": [name, f"plain {name}", f"plain {name} #{idx}"],
                    "zh": ["瓶子", "普通瓶子", f"普通瓶子{idx}"],
                }
            },
            ensure_ascii=False,
        )
    )
    if usd:
        (folder / usd).write_bytes(b"#usda 1.0\n")


class PickAnythingAlignmentAndCapTests(unittest.TestCase):
    def test_libraries_aligned_with_global_configs(self):
        self.assertEqual(pa_pick.LIBRARIES, OBJECT_LIBRARIES)
        self.assertEqual(pa_pick.LIBRARIES[0], "Real2Sim")

    def test_scan_precedence_and_skips_newton_without_usd(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Same (cat, idx) in both Real2Sim and RoboDojo: Real2Sim must win (matching object_dir)
            _write_fake_obj(
                tmp, "Real2Sim", "mug", 1, size=(0.05, 0.05, 0.09), mass=0.20, family="cup", name="real mug"
            )
            _write_fake_obj(tmp, "RoboDojo", "mug", 1, size=(0.06, 0.06, 0.11), mass=0.30, family="cup", name="old mug")
            # Newton-only asset without object.usd / object.usdz must be skipped
            _write_fake_obj(tmp, "Real2Sim", "rubber_cable", 0, size=(0.04, 0.04, 0.04), mass=0.05, usd=None)
            _write_fake_obj(tmp, "Real2Sim", "bubble_mailer", 0, size=(0.04, 0.04, 0.04), mass=0.05, usd="object.usda")
            # Noncommercial still scanned by scan(), excluded by commercial()
            _write_fake_obj(tmp, "RoboDojo", "geniesim_cup", 0, size=(0.05, 0.05, 0.08), mass=0.15)
            _write_fake_obj(tmp, "RoboDojo", "partnet_box", 0, size=(0.05, 0.05, 0.08), mass=0.15)
            found = pa_pick.scan(tmp)
            by = {(o["cat"], o["idx"]): o for o in found}
            self.assertIn(("mug", 1), by)
            self.assertEqual(by[("mug", 1)]["name"], "real mug")
            self.assertEqual(by[("mug", 1)]["size"], [0.05, 0.05, 0.09])
            self.assertNotIn(("rubber_cable", 0), by)
            self.assertNotIn(("bubble_mailer", 0), by)
            comm = pa_pick.commercial(found)
            self.assertEqual([(o["cat"], o["idx"]) for o in comm], [("mug", 1)])

    def test_cap_groups_caps_variants_but_preserves_distinct_commercial_objects(self):
        objs = []
        # 48 FMB pegs across 6 discrete sizes x 8 colors -> capped at 4
        for s_i in range(6):
            for c_i in range(8):
                idx = s_i * 8 + c_i
                objs.append(
                    dict(
                        cat="fmb_peg_hexagon",
                        idx=idx,
                        family="peg",
                        name="hexagon peg",
                        size=[0.03 + 0.004 * s_i, 0.03 + 0.004 * s_i, 0.06],
                        mass=0.05,
                    )
                )
        # 8 wood_block_cube colors -> capped at 4
        for i in range(8):
            objs.append(
                dict(
                    cat="wood_block_cube",
                    idx=i,
                    family="block",
                    name="cube block",
                    size=[0.03, 0.03, 0.03],
                    mass=0.02,
                )
            )
        # 10 RoboDojo cubes -> capped at 4
        for i in range(10):
            objs.append(
                dict(cat="cube", idx=i, family="block", name="cube block", size=[0.035, 0.035, 0.035], mass=0.1)
            )
        # 20 distinct-size GSO packaged products -> all 20 preserved
        for i in range(20):
            objs.append(
                dict(
                    cat="gso_consumer_goods",
                    idx=i,
                    family="goods",
                    name="packaged product",
                    size=[0.03 + 0.0015 * i, 0.08 + 0.002 * i, 0.10],
                    mass=0.15,
                )
            )
        # 10 identical-size (including rotated w/d swap) sand3d dropper bottles -> capped at 4
        for i in range(10):
            w, d = (0.03, 0.05) if i % 2 == 0 else (0.05, 0.03)
            objs.append(
                dict(
                    cat="sand3d_packaging",
                    idx=i,
                    family="bottle",
                    name="dropper bottle",
                    size=[w, d, 0.09],
                    mass=0.08,
                )
            )

        capped = pa_pick.cap_groups(objs)
        by_cat = {}
        for o in capped:
            by_cat.setdefault(o["cat"], []).append(o)
        self.assertEqual(len(by_cat["fmb_peg_hexagon"]), 4)
        self.assertEqual(len(by_cat["wood_block_cube"]), 4)
        self.assertEqual(len(by_cat["cube"]), 4)
        self.assertEqual(len(by_cat["gso_consumer_goods"]), 20)
        self.assertEqual(len(by_cat["sand3d_packaging"]), 4)

    def test_cap_groups_edge_cases(self):
        self.assertEqual(pa_pick.cap_groups([]), [])
        sample = [
            dict(cat="obja_can", idx=2, family="can", name="can"),
            dict(cat="obja_can", idx=0, family="can", name="can"),
            dict(cat="obja_can", idx=1, family="can", name="can"),
        ]
        self.assertEqual(pa_pick.cap_groups(sample, cap=0), [])
        self.assertEqual([o["idx"] for o in pa_pick.cap_groups(sample, cap=None)], [0, 1, 2])
        self.assertEqual(len(pa_pick.cap_groups(sample, cap=2)), 2)


class Release80PoolsContractTests(unittest.TestCase):
    def test_pick_r80_pool_commercial_coverage_and_layouts(self):
        doc = json.loads(pa_pick.POOL_R80.read_text())
        self.assertTrue(doc.get("commercial_only"))
        self.assertGreaterEqual(doc.get("release", 0), 80)
        pool = pa_pick.load_pool(pa_pick.POOL_R80)
        self.assertGreater(len(pool), 1000)

        # Strictly commercial-only and valid geometry/mass
        for o in pool:
            self.assertFalse(o["cat"].startswith(pa_pick.NONCOMMERCIAL), o["cat"])
            self.assertTrue(pa_pick.graspable(o["size"], o["mass"]), o)

        # Covers all new Release #80 commercial libraries without over-pruning coarse categories
        prefixes = {
            "gso_",
            "obja_",
            "robocasa_",
            "simready_",
            "palatial_",
            "thor_",
            "usdcraft_",
            "ph_",
            "video2data_",
        }
        for pfx in prefixes:
            self.assertTrue(any(o["cat"].startswith(pfx) for o in pool), f"missing {pfx}")
        self.assertGreater(sum(o["cat"] == "gso_consumer_goods" for o in pool), 50)
        self.assertGreater(sum(o["cat"] == "obja_beverage_can" for o in pool), 20)
        for cat in {o["cat"] for o in pool if o["cat"].startswith(pa_pick.VARIANT_PREFIXES)}:
            self.assertLessEqual(sum(o["cat"] == cat for o in pool), pa_pick.GROUP_CAP, cat)

        # Smoke-screened Release #80 outliers are recorded in EXCLUDED and removed by round_pool / usable
        usable = pal.round_pool("g1d_pick_anything-r8", commercial=True, pool=pool)
        usable_ids = {f"{o['cat']}/{o['idx']:05d}" for o in usable}
        self.assertFalse(any(o["cat"] == "sand3d_vehicle" for o in usable))
        for outlier in ("thor_apple/00021", "thor_egg/00007", "gso_action_figure/00002"):
            self.assertIn(outlier, pa_pick.EXCLUDED)
            self.assertNotIn(outlier, usable_ids)

        # Layouts (16D & 19D wholebody) + needed_assets work end-to-end
        with tempfile.TemporaryDirectory() as tmp:
            tpal.fake_assets(tmp, usable)
            gen16 = pal.Generator(tmp, usable, round_="g1d_pick_anything-r80-test")
            gen19 = pal.Generator(tmp, usable, round_="g1d_pick_anything-wb19-r80-test", wholebody=True)
            for i in range(10):
                lay16 = gen16.layout("g1d", 2000, i)
                lay19 = gen19.layout("g1d_shenzhen_lab", 2000, i)
                self.assertIn("target", {e["label"] for es in lay16["Rigid"].values() for e in es})
                self.assertIn("wholebody", lay19["Generalization"])
        needs = needed_assets.needed(env_cfg="g1d_wb", task="g1d_pick_anything", pools=[pa_pick.POOL_R80])
        self.assertTrue(any("gso_consumer_goods" in line for line in needs))
        self.assertTrue(any("obja_beverage_can" in line for line in needs))

    def test_sharpa_uncapped_screening_r2_receptacles_and_r80_pool(self):
        self.assertIsNone(sxa.DEFAULT_FAMILY_CAP)
        self.assertIsNone(sxa.DEFAULT_PRIM_CAPS)
        self.assertEqual(sxa.RECEPTACLES.name, "place_anything_receptacles_r96.json")
        self.assertEqual(sxa.RECEPTACLES_R2.name, "place_anything_receptacles_r2.json")
        self.assertEqual(sxa.RECEPTACLES_R80.name, "place_anything_receptacles_r80.json")

        # Frozen r2 (15 train supports after removing 7 Sand3D-SimReady duplicates) & r80 (49) remain intact;
        # default r96 expands to >=65 train supports
        r2_recs = pa_place.load_receptacles(sxa.RECEPTACLES_R2)
        self.assertEqual(len(pa_place.of_kind(r2_recs, "support", "train")), 15)
        default_recs = pa_place.load_receptacles(sxa.RECEPTACLES)
        self.assertGreaterEqual(len(pa_place.of_kind(default_recs, "support", "train")), 65)

        # Uncapped screen_pool must not truncate >112 objects or >6 per family
        synth = [
            dict(cat="obja_bottle", idx=i, family="bottle", name="bottle", size=[0.05, 0.05, 0.12], mass=0.18)
            for i in range(150)
        ] + [
            dict(cat="geniesim_cup", idx=0, family="cup", name="cup", size=[0.05, 0.05, 0.10], mass=0.15),
            dict(cat="sand3d_vehicle", idx=0, family="auto part", name="part", size=[0.05, 0.05, 0.10], mass=0.15),
            dict(cat="thor_egg", idx=7, family="food", name="whole egg", size=[0.068, 0.0973, 0.068], mass=0.2253),
        ]
        uncapped = sxa.screen_pool(pick_pool=synth)
        self.assertEqual(len(uncapped), 150)
        self.assertEqual(len(sxa.screen_pool(pick_pool=synth, family_cap=6)), 6)
        self.assertEqual(len(sxa.screen_pool(pick_pool=synth, prim_caps={"power_wrap": 10})), 10)
        self.assertEqual(len(sxa.screen_pool(pick_pool=synth, family_cap=0)), 0)

        # Committed Sharpa Release #80 pool matches screen_pool(POOL_R80)
        pick_r80 = pa_pick.load_pool(pa_pick.POOL_R80)
        expected = sxa.screen_pool(pick_pool=pick_r80)
        committed = sxa.load_pool(sxa.POOL_R80)
        self.assertEqual(committed, expected)
        self.assertGreater(len(committed), 500)
        self.assertEqual({o["primitive"] for o in committed}, set(sxa.PRIMITIVES))
        for o in committed:
            self.assertFalse(o["cat"].startswith(pa_pick.NONCOMMERCIAL), o["cat"])
            self.assertNotIn(o["cat"], pa_pick.excluded(None))
            self.assertNotIn(f"{o['cat']}/{o['idx']:05d}", pa_pick.excluded(None))
            self.assertEqual(sxa.select_primitive(o["size"], o["mass"]), o["primitive"])

        # Layout hooks with POOL_R80 and upgraded default receptacles (plus explicit r2 reproducibility)
        rng = random.Random(20261127)
        default_ids = {r["id"] for r in default_recs}
        r2_ids = {r["id"] for r in r2_recs}
        r80_plus_ids = default_ids - r2_ids
        seen_recs = set()
        for i in range(60):
            place_rigid, drawn = sxa.place_layout(rng, index=i, kind="support", pool=committed)
            self.assertIn("target", {e["label"] for es in place_rigid.values() for e in es})
            seen_recs.add(drawn["receptacle"])
        self.assertTrue(seen_recs <= default_ids)
        self.assertTrue(seen_recs & r80_plus_ids, "place_layout should draw from R80/R96 supports by default")

        put_rigid, _ = sxa.place_layout(rng, index=0, kind="container", pool=committed)
        self.assertIn("receptacle", {e["label"] for es in put_rigid.values() for e in es})
        ho_rigid, ho_drawn = sxa.handover_layout(rng, index=0, pool=committed)
        self.assertIn("receptacle", {e["label"] for es in ho_rigid.values() for e in es})
        self.assertIn(ho_drawn["receptacle"], default_ids)
        # Frozen r2 remains reproducible via explicit receptacles=
        _, ho_r2 = sxa.handover_layout(rng, index=0, pool=committed, receptacles=r2_recs)
        self.assertIn(ho_r2["receptacle"], r2_ids)

    def test_handover_r80_pool_and_layouts(self):
        from scripts.datagen import handover_anything_layouts as hal
        from scripts.objects import handover_anything as ho

        doc = json.loads(ho.POOL_R80.read_text())
        self.assertEqual(doc["release"], 80)
        self.assertEqual(doc["source_pool"], pa_pick.POOL_R80.name)
        usable = ho.load_pool(ho.POOL_R80)
        self.assertGreaterEqual(len(usable), 250)
        # Inherited v1 screening marks and pick_anything EXCLUDED remain filtered
        kept_ids = {(o["cat"], o["idx"]) for o in usable}
        self.assertFalse({c for c, _ in kept_ids} & {"game_controller", "hammer", "sand3d_vehicle"})
        for o in usable:
            self.assertFalse(o["cat"].startswith(pa_pick.NONCOMMERCIAL), o["cat"])
            self.assertGreaterEqual(ho.long_side(o["size"]), ho.RULES["long"])
            self.assertLessEqual(o["mass"], ho.RULES["mass"])

        r2_recs = pa_place.load_receptacles(hal.RECEPTACLES)
        order = ho.order(usable, r2_recs)
        self.assertEqual(len(order), len(usable))

        pick_r80 = pa_pick.load_pool(pa_pick.POOL_R80)
        with tempfile.TemporaryDirectory() as tmp:
            tpal.fake_assets(tmp, pick_r80)
            tpal.fake_assets(
                tmp, [dict(cat=r["cat"], idx=r["idx"], size=r["size"], mass=r["mass"] or 0.2) for r in r2_recs]
            )
            gen = hal.Generator(tmp, pool=usable, distractors=pick_r80, receptacles=r2_recs, wholebody=True)
            for i in range(10):
                lay = gen.layout("g1d", 2200, i)
                labels = {e["label"] for es in lay["Rigid"].values() for e in es}
                self.assertIn("target", labels)
                self.assertIn("receptacle", labels)
                self.assertIn("wholebody", lay["Generalization"])

    def test_sort_r80_expanded_classes_and_layouts(self):
        from scripts.datagen import sort_anything_layouts as sal
        from scripts.datagen.test_place_anything import fake_receptacle_assets
        from scripts.objects import object_names, sort_anything as sa

        names = object_names.load()
        pick_r80 = pa_pick.load_pool(pa_pick.POOL_R80)
        # Every Release #80 Pick pool item has an entry in object_names.json
        missing = [sa.oid(o) for o in pick_r80 if sa.oid(o) not in names]
        self.assertEqual(missing, [])

        recs = pa_place.load_receptacles(sal.RECEPTACLES)
        classes = sa.class_pool(pick_r80, names, recs)
        self.assertGreaterEqual(len(classes), 28)
        total = sum(len(v) for v in classes.values())
        self.assertGreaterEqual(total, 950)
        for c, objs in classes.items():
            self.assertGreaterEqual(len(objs), sa.MAX_PER_CLASS, c)
        # Pairwise compatibility preserved for fruit vs vegetable, while food conflicts with both
        self.assertTrue(sa.compatible(["fruit", "vegetable"]))
        self.assertFalse(sa.compatible(["food", "fruit"]))
        self.assertFalse(sa.compatible(["food", "vegetable"]))
        self.assertFalse(sa.compatible(["tool", "hardware"]))
        self.assertIn("hardware", classes)
        self.assertTrue(any(o["cat"].startswith("usdcraft_") for o in classes["hardware"]))

        with tempfile.TemporaryDirectory() as tmp:
            tpal.fake_assets(tmp, pick_r80)
            fake_receptacle_assets(tmp, recs)
            gen = sal.Generator(tmp, pool=pick_r80, receptacles=recs, names=names, round_=f"{sa.TASK}-r2")
            for i in range(10):
                lay = gen.layout("g1d", 2300, i)
                self.assertIn("sort", lay["Generalization"])
                self.assertTrue(sa.compatible(lay["Generalization"]["sort"]["classes"]))


class PlaceAnythingCandidatesAndMergeTests(unittest.TestCase):
    def _write_rec_obj(
        self,
        root,
        lib,
        cat,
        idx,
        size,
        family,
        en_name,
        mass=0.2,
        usd="object.usd",
        source=None,
    ):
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
                        "category": {"en": family, "zh": "容器"},
                        "en": [en_name, f"plain {en_name}", f"plain {en_name} #{idx}"],
                        "zh": ["容器", "普通容器", f"普通容器{idx}"],
                    }
                },
                ensure_ascii=False,
            )
        )
        if usd:
            (folder / usd).write_bytes(b"#usda 1.0\n")

    def test_candidates_precedence_usd_commercial_cutting_board_and_licenses(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Cross-library dedup: Real2Sim must shadow RoboDojo for same (cat, idx)
            self._write_rec_obj(tmp, "Real2Sim", "bowl", 1, (0.14, 0.14, 0.06), "bowl", "ceramic bowl")
            self._write_rec_obj(tmp, "RoboDojo", "bowl", 1, (0.16, 0.16, 0.08), "bowl", "old bowl")
            # Cutting board support (previously missing from SUPPORT_FAMILIES)
            self._write_rec_obj(
                tmp, "RoboDojo", "simready_cuttingBoard_e01", 0, (0.20, 0.28, 0.015), "cutting board", "cutting board"
            )
            # Newton-only / raw SimReady without object.usd(z) must be skipped
            self._write_rec_obj(
                tmp, "RoboDojo", "simready_raw_plate", 0, (0.20, 0.20, 0.02), "plate", "plate", usd="raw.usda"
            )
            self._write_rec_obj(tmp, "Real2Sim", "vbd_tray", 0, (0.20, 0.20, 0.02), "tray", "tray", usd=None)
            # Non-commercial prefix or license must be skipped
            self._write_rec_obj(tmp, "RoboDojo", "geniesim_bowl", 0, (0.14, 0.14, 0.06), "bowl", "bowl")
            self._write_rec_obj(tmp, "RoboDojo", "partnet_box", 0, (0.14, 0.14, 0.08), "box", "box")
            self._write_rec_obj(
                tmp,
                "RoboDojo",
                "custom_bowl",
                0,
                (0.14, 0.14, 0.06),
                "bowl",
                "bowl",
                source={"license": "CC-BY-NC-4.0"},
            )
            # Stationery: hardcover book & notebook allowed, pen rejected
            self._write_rec_obj(
                tmp,
                "RoboDojo",
                "obja_book",
                7,
                (0.17, 0.24, 0.03),
                "stationery",
                "hardcover book",
                source={"license": "CC0"},
            )
            self._write_rec_obj(tmp, "RoboDojo", "obja_pen", 1, (0.10, 0.15, 0.02), "stationery", "ballpoint pen")
            # Tableware / kitchenware refinements + Sand3D support-only + FMB board excluded
            self._write_rec_obj(
                tmp, "RoboDojo", "simready_dishware_plate_a04", 0, (0.20, 0.20, 0.015), "tableware", "dishware plate"
            )
            self._write_rec_obj(
                tmp, "RoboDojo", "video2data_cutting_board", 0, (0.20, 0.28, 0.012), "kitchenware", "cutting board"
            )
            self._write_rec_obj(tmp, "RoboDojo", "ph_dish", 8, (0.09, 0.25, 0.02), "dish", "wooden spoon")
            self._write_rec_obj(
                tmp,
                "RoboDojo",
                "sand3d_tray",
                0,
                (0.18, 0.22, 0.03),
                "tray",
                "serving tray",
                source={"dataset": "Sandflow/sand3d-articraft"},
            )
            self._write_rec_obj(
                tmp,
                "RoboDojo",
                "sand3d_dup_tray",
                0,
                (0.18, 0.22, 0.03),
                "tray",
                "serving tray",
                source={"dataset": "Sandflow/sand3d-simready"},
            )
            self._write_rec_obj(tmp, "FMB", "fmb_peg_board", 0, (0.23, 0.23, 0.04), "board", "peg board")
            self._write_rec_obj(
                tmp,
                "RoboDojo",
                "robocasa_bowl",
                0,
                (0.15, 0.15, 0.07),
                "bowl",
                "round bowl",
                source={"license": "CC-BY-4.0"},
            )

            found = pa_place.candidates(tmp)
            by = {c["rel"]: c for c in found}
            self.assertIn("Real2Sim/Rigid/bowl/00001", by)
            self.assertNotIn("RoboDojo/Rigid/bowl/00001", by)
            self.assertEqual(by["Real2Sim/Rigid/bowl/00001"]["license"], "OpenFlywheel (MIT)")
            self.assertTrue(by["RoboDojo/Rigid/simready_cuttingBoard_e01/00000"]["sup"])
            self.assertEqual(
                by["RoboDojo/Rigid/simready_cuttingBoard_e01/00000"]["license"], "CC-BY-4.0 (NVIDIA SimReady)"
            )
            self.assertNotIn("RoboDojo/Rigid/simready_raw_plate/00000", by)
            self.assertNotIn("Real2Sim/Rigid/vbd_tray/00000", by)
            self.assertNotIn("RoboDojo/Rigid/geniesim_bowl/00000", by)
            self.assertNotIn("RoboDojo/Rigid/partnet_box/00000", by)
            self.assertNotIn("RoboDojo/Rigid/custom_bowl/00000", by)
            self.assertIn("RoboDojo/Rigid/obja_book/00007", by)
            self.assertEqual(by["RoboDojo/Rigid/obja_book/00007"]["license"], "CC0 (MolmoSpaces Objaverse)")
            self.assertNotIn("RoboDojo/Rigid/obja_pen/00001", by)
            self.assertTrue(by["RoboDojo/Rigid/simready_dishware_plate_a04/00000"]["sup"])
            self.assertTrue(by["RoboDojo/Rigid/video2data_cutting_board/00000"]["sup"])
            self.assertEqual(by["RoboDojo/Rigid/video2data_cutting_board/00000"]["license"], "CC-BY-4.0 (Video2Data)")
            self.assertNotIn("RoboDojo/Rigid/ph_dish/00008", by)
            # Untextured Sand3D models are excluded by default; opt-in exclude_sand3d=False still keeps support-only
            self.assertNotIn("RoboDojo/Rigid/sand3d_tray/00000", by)
            self.assertNotIn("RoboDojo/Rigid/sand3d_dup_tray/00000", by)
            by_keep_s3d = {c["rel"]: c for c in pa_place.candidates(tmp, exclude_sand3d=False)}
            self.assertTrue(by_keep_s3d["RoboDojo/Rigid/sand3d_tray/00000"]["sup"])
            self.assertFalse(by_keep_s3d["RoboDojo/Rigid/sand3d_tray/00000"]["con"])
            self.assertNotIn("RoboDojo/Rigid/sand3d_dup_tray/00000", by_keep_s3d)
            self.assertNotIn("FMB/Rigid/fmb_peg_board/00000", by)
            self.assertEqual(by["RoboDojo/Rigid/robocasa_bowl/00000"]["license"], "CC-BY-4.0 (RoboCasa)")

    def test_license_of_covers_all_release80_libraries(self):
        cases = {
            ("RoboDojo", "robocasa_bowl"): "CC-BY-4.0 (RoboCasa)",
            ("RoboDojo", "gso_object"): "CC-BY-4.0 (GSO)",
            ("RoboDojo", "obja_bowl"): "CC-BY-4.0 (MolmoSpaces Objaverse)",
            ("RoboDojo", "palatial_plate"): "CC-BY-4.0 (Palatial NV)",
            ("RoboDojo", "thor_bowl"): "CC-BY-4.0 (MolmoSpaces THOR)",
            ("RoboDojo", "ph_dish"): "CC0-1.0 (Poly Haven)",
            ("RoboDojo", "usdcraft_box"): "Apache-2.0 (USDCraft-10K)",
            ("RoboDojo", "video2data_dark_blue_book"): "CC-BY-4.0 (Video2Data)",
            ("RoboDojo", "rfw_soup_bowl"): "Apache-2.0 (RoboFlywheel)",
            ("RoboDojo", "clutter_book"): "MIT (RoboDojo repository; clutter library from ManiTwin-100K, Apache-2.0)",
            ("RoboDojo", "dex_lidded_cup"): "OpenFlywheel (MIT)",
            ("FMB", "fmb_peg_round"): "CC-BY-4.0 (FMB)",
        }
        for (lib, cat), expected in cases.items():
            self.assertEqual(pa_place.license_of(lib, cat), expected, (lib, cat))

    def test_merge_pool_preserves_base_splits_marks_and_left_out(self):
        geom = {
            "region": {"center": [0.0, 0.0], "half": [0.06, 0.06], "radius": 0.06},
            "floor": -0.02,
            "rim": 0.03,
            "top": 0.03,
            "bottom": -0.03,
        }

        def mk(rid, kind, size=(0.15, 0.15, 0.06), split="train", screened_out=None):
            lib, _, cat, idx = rid.split("/")
            r = dict(
                id=rid,
                library=lib,
                cat=cat,
                idx=int(idx),
                family="bowl" if kind == "container" else "plate",
                names={},
                license="CC-BY-4.0",
                size=list(size),
                mass=0.2,
                mass_estimated=False,
                kinds=[kind],
                geometry={kind: geom},
                split={kind: split},
            )
            if screened_out:
                r["screened_out"] = screened_out
            return r

        base_rec = mk("Real2Sim/Rigid/bowl/00000", "container", split="eval", screened_out={"container": "0/3"})
        base_doc = dict(
            release=38,
            margin=0.01,
            receptacles=[base_rec],
            rejected={"Real2Sim/Rigid/bad/00000": "leans"},
            left_out_r2={"RoboDojo/Rigid/simready_misc_notebook_a03/00000": "2/11 accepted"},
        )
        new_pool = [
            mk("Real2Sim/Rigid/bowl/00000", "container", split="train"),  # duplicate of base
            mk("RoboDojo/Rigid/simready_misc_notebook_a03/00000", "support", size=(0.17, 0.23, 0.01)),  # in left_out_r2
            mk("RoboDojo/Rigid/palatial_plate/00009", "support", size=(0.35, 0.20, 0.02)),  # measured size > 0.32
            *[mk(f"RoboDojo/Rigid/robocasa_bowl/{i:05d}", "container") for i in range(7)],
        ]
        merged = pa_place.merge_pool(
            base_doc, new_pool, {"RoboDojo/Rigid/robocasa_bowl/00099": "no region"}, release=80, added_in="r80"
        )
        self.assertTrue(merged["commercial_only"])
        self.assertEqual(merged["release"], 80)
        self.assertEqual(merged["receptacles"][0], base_rec)  # base untouched (eval + screened_out preserved)
        added = merged["receptacles"][1:]
        self.assertEqual(len(added), 7)
        self.assertTrue(all(r["added_in"] == "r80" for r in added))
        self.assertEqual(sum(r["split"]["container"] == "eval" for r in added), 1)
        self.assertIn("RoboDojo/Rigid/simready_misc_notebook_a03/00000", merged["left_out_r80"])
        self.assertIn("RoboDojo/Rigid/palatial_plate/00009", merged["left_out_r80"])
        self.assertIn("RoboDojo/Rigid/robocasa_bowl/00099", merged["rejected_r80"])

        # Cross-library base_left / rejected dedup + invalid container geometry + deep-copy isolation
        shallow_geom = dict(geom, floor=0.0596, rim=0.078, top=0.078, bottom=-0.0757)
        overhead_geom = dict(geom, floor=-0.08, rim=-0.01, top=0.11, bottom=-0.09)
        extra_pool = [
            dict(mk("Real2Sim/Rigid/simready_misc_notebook_a03/00000", "support", size=(0.17, 0.23, 0.01))),
            dict(
                mk("RoboDojo/Rigid/ph_container/00004", "container", size=(0.12, 0.12, 0.15)),
                geometry={"container": shallow_geom},
            ),
            dict(
                mk("RoboDojo/Rigid/robocasa_basket/00012", "container", size=(0.25, 0.25, 0.20)),
                geometry={"container": overhead_geom},
            ),
        ]
        merged2 = pa_place.merge_pool(
            base_doc,
            extra_pool,
            {"RoboDojo/Rigid/bowl/00000": "duplicate under another lib"},
            release=80,
            added_in="r80",
        )
        self.assertEqual(len(merged2["receptacles"]), 1)
        self.assertIn("Real2Sim/Rigid/simready_misc_notebook_a03/00000", merged2["left_out_r80"])
        self.assertIn("RoboDojo/Rigid/ph_container/00004", merged2["left_out_r80"])
        self.assertIn("RoboDojo/Rigid/robocasa_basket/00012", merged2["left_out_r80"])
        self.assertNotIn("RoboDojo/Rigid/bowl/00000", merged2["rejected_r80"])
        merged2["receptacles"][0]["split"]["container"] = "train"
        self.assertEqual(base_doc["receptacles"][0]["split"]["container"], "eval")

    def test_container_geometry_and_candidate_guards(self):
        import numpy as np

        xs = np.arange(-0.1, 0.1, 0.0025)
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        r = np.hypot(gx, gy)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # 1) Sealed tall tin can: 15 cm tall, 1.8 cm stamped lid depression on top (depth/h = 0.12 < 0.25)
            can_h = np.where(r <= 0.06, np.where(r <= 0.05, 0.060, 0.078), np.nan)
            can_lvl = np.where(np.isnan(can_h), np.nan, np.maximum(can_h, 0.078))
            can_cav = ~np.isnan(can_h) & (can_lvl - can_h >= 0.01)
            p_can = tmp / "can.npz"
            np.savez(p_can, xs=xs, ys=xs, height=can_h, level=can_lvl, cavity=can_cav, root_z=0.075)
            self.assertNotIn("container", pa_place.geometry(p_can))

            # 2) Overhead obstacle (top - rim = 0.13 m > MAX_OVERHEAD)
            bask_h = np.where(r <= 0.08, np.where(r <= 0.06, -0.08, -0.01), np.nan)
            bask_h[np.abs(gx) <= 0.005] = 0.12  # tall arch handle
            bask_lvl = np.where(np.isnan(bask_h), np.nan, np.where(r <= 0.06, -0.01, bask_h))
            bask_cav = ~np.isnan(bask_h) & (bask_lvl - bask_h >= 0.01)
            p_bask = tmp / "bask.npz"
            np.savez(p_bask, xs=xs, ys=xs, height=bask_h, level=bask_lvl, cavity=bask_cav, root_z=0.09)
            self.assertNotIn("container", pa_place.geometry(p_bask))

            # 3) build_pool rejects leaky container (escaped > MAX_ESCAPED)
            chk = tmp / "chk"
            (chk / "cavity").mkdir(parents=True)
            bowl_h = np.where(r <= 0.08, np.where(r <= 0.07, -0.03, 0.02), np.nan)
            bowl_lvl = np.where(np.isnan(bowl_h), np.nan, np.maximum(bowl_h, 0.02))
            bowl_cav = ~np.isnan(bowl_h) & (bowl_lvl - bowl_h >= 0.01)
            np.savez(
                chk / "cavity" / "000.npz", xs=xs, ys=xs, height=bowl_h, level=bowl_lvl, cavity=bowl_cav, root_z=0.03
            )
            cups = {
                "RoboDojo/Rigid/leaky_bowl/00000": dict(
                    stand_tilt_deg=0.1, size_m=[0.16, 0.16, 0.05], cavity_depth_mm=50.0, escaped=0.25
                )
            }
            (chk / "metrics.json").write_text(json.dumps(dict(cups=cups, failed_load={})))
            pool, rej = pa_place.build_pool(
                [chk],
                [
                    dict(
                        rel="RoboDojo/Rigid/leaky_bowl/00000",
                        fam="bowl",
                        sup=False,
                        con=True,
                        mass=0.2,
                        names={},
                        license="CC-BY-4.0",
                    )
                ],
            )
            self.assertEqual(pool, [])
            self.assertIn("RoboDojo/Rigid/leaky_bowl/00000", rej)

            # 4) candidates() excludes multi_body & runtime_validated=False, includes drinkware & kitchenware containers
            assets = tmp / "Assets"
            self._write_rec_obj(
                assets,
                "RoboDojo",
                "palatial_bowl",
                7,
                (0.16, 0.16, 0.15),
                "bowl",
                "bowl stack",
                source={"license": "CC-BY-4.0", "physics_kind": "multi_body"},
            )
            self._write_rec_obj(
                assets,
                "RoboDojo",
                "rfw_soup_bowl",
                0,
                (0.12, 0.12, 0.058),
                "bowl",
                "red bowl",
                source={"license": "Apache-2.0", "runtime_validated": False},
            )
            self._write_rec_obj(
                assets,
                "RoboDojo",
                "obja_mug",
                9,
                (0.12, 0.10, 0.09),
                "drinkware",
                "coffee mug",
                source={"license": "CC-BY-4.0"},
            )
            self._write_rec_obj(
                assets,
                "RoboDojo",
                "obja_teapot",
                5,
                (0.23, 0.15, 0.13),
                "drinkware",
                "brew teapot",
                source={"license": "CC-BY-4.0"},
            )
            self._write_rec_obj(
                assets,
                "RoboDojo",
                "usdcraft_coffee_mug",
                0,
                (0.09, 0.12, 0.11),
                "kitchenware",
                "coffee mug",
                source={"license": "Apache-2.0"},
            )
            self._write_rec_obj(
                assets,
                "RoboDojo",
                "palatial_kitchenware",
                75,
                (0.16, 0.08, 0.18),
                "kitchenware",
                "knife holder",
                source={"license": "CC-BY-4.0"},
            )
            got = {c["rel"]: c for c in pa_place.candidates(assets)}
            self.assertNotIn("RoboDojo/Rigid/palatial_bowl/00007", got)
            self.assertNotIn("RoboDojo/Rigid/rfw_soup_bowl/00000", got)
            self.assertNotIn("RoboDojo/Rigid/obja_teapot/00005", got)
            self.assertNotIn("RoboDojo/Rigid/palatial_kitchenware/00075", got)
            self.assertTrue(got["RoboDojo/Rigid/obja_mug/00009"]["con"])
            self.assertTrue(got["RoboDojo/Rigid/usdcraft_coffee_mug/00000"]["con"])

            # 5) screen_stats skips incomplete sidecars and filters by kind
            p1 = tmp / "ep1.json"
            p2 = tmp / "ep2.json"
            p3 = tmp / "ep3.json"
            p1.write_text(json.dumps({"skip_reason": "unstable"}))
            p2.write_text(
                json.dumps(
                    {
                        "kind": "support",
                        "accepted": True,
                        "receptacle": {"id": "RoboDojo/Rigid/palatial_tray/00001"},
                        "objects": {"target": ["cube", 0]},
                    }
                )
            )
            p3.write_text(
                json.dumps(
                    {
                        "kind": "container",
                        "accepted": False,
                        "receptacle": {"id": "RoboDojo/Rigid/palatial_tray/00001"},
                        "objects": {"target": ["cube", 0]},
                    }
                )
            )
            st_con = pa_place.screen_stats(
                [p1, p2, p3], [{"cat": "cube", "idx": 0, "family": "block"}], kind="container"
            )
            self.assertEqual(st_con["receptacle"]["RoboDojo/Rigid/palatial_tray/00001"], [0, 1])

    def test_release_and_v2_index_r80_attribution(self):
        from scripts.datagen import pick_anything_v2_index as idx, place_anything_release as rel

        self.assertEqual(idx.source("palatial_cup"), ("Palatial NV", "CC-BY-4.0"))
        self.assertEqual(idx.source("robocasa_bowl"), ("RoboCasa", "CC-BY-4.0"))
        self.assertEqual(idx.source("obja_book"), ("MolmoSpaces Objaverse", "CC-BY-4.0"))
        self.assertEqual(idx.source("gso_object"), ("Google Scanned Objects", "CC-BY-4.0"))
        self.assertEqual(idx.source("ph_container"), ("Poly Haven", "CC0-1.0"))
        self.assertEqual(idx.source("usdcraft_coffee_mug"), ("USDCraft-10K", "Apache-2.0"))
        self.assertEqual(idx.source("partnet_box"), ("PartNet-Mobility", "non-commercial"))
        self.assertIn(idx.source("partnet_box")[1], idx.NONCOMMERCIAL)

        recs = rel.receptacle_sources(pa_place.RECEPTACLES_R80)
        qualities = [
            dict(
                objects=dict(
                    target=["palatial_cup", 1],
                    receptacle=["palatial_cutting_board", 6],
                    distractor_0=["obja_notebook", 9],  # second receptacle (other_receptacle)
                    distractor_1=["gso_object", 10],
                )
            )
        ]
        counts, added = rel.tally(qualities, recs)
        self.assertEqual(added.get("r80"), 1)
        self.assertIn(("Palatial NV", "CC-BY-4.0"), counts["target"])
        self.assertIn(("RoboDojo", "CC-BY-4.0 (MolmoSpaces Objaverse)"), counts["distractor"])
        self.assertIn(("Google Scanned Objects", "CC-BY-4.0"), counts["distractor"])
        md = rel.section(counts, added, 1, new_in="r80")
        self.assertIn("No object on the table has a non-commercial license", md)
        nc_md = rel.section({"target": {("PartNet-Mobility", "CC-BY-NC-4.0 (custom)"): [1, 1]}}, {}, 1)
        self.assertIn("Non-commercial licenses on the table:", nc_md)

    def test_place_put_r80_receptacles_pool_and_layouts(self):
        from scripts.datagen import place_anything_layouts as place_lay
        from scripts.datagen.test_place_anything import fake_receptacle_assets
        from scripts.objects import object_names

        doc = json.loads(pa_place.RECEPTACLES_R80.read_text())
        r2_doc = json.loads(pa_place.RECEPTACLES_R2.read_text())
        self.assertTrue(doc.get("commercial_only"))
        self.assertGreaterEqual(doc.get("release", 0), 80)
        self.assertEqual(doc.get("round"), "r80")

        recs = pa_place.load_receptacles(pa_place.RECEPTACLES_R80)
        r2_recs = r2_doc["receptacles"]
        # Frozen r2 receptacles preserved verbatim (no eval leakage, screened_out kept)
        self.assertEqual(recs[: len(r2_recs)], r2_recs)
        added = [r for r in recs if r.get("added_in") == "r80"]
        self.assertGreaterEqual(len(added), 200)

        sup_train = pa_place.of_kind(recs, "support", "train")
        sup_eval = pa_place.of_kind(recs, "support", "eval")
        con_train = pa_place.of_kind(recs, "container", "train")
        con_eval = pa_place.of_kind(recs, "container", "eval")
        self.assertGreaterEqual(len(sup_train), 45)
        self.assertGreaterEqual(len(sup_eval), 9)
        self.assertGreaterEqual(len(con_train), 240)
        self.assertGreaterEqual(len(con_eval), 40)

        names = object_names.load()
        seen_keys = set()
        for r in recs:
            key = (r["cat"], r["idx"])
            self.assertNotIn(key, seen_keys, key)
            seen_keys.add(key)
            self.assertFalse(r["cat"].startswith(pa_place.NONCOMMERCIAL), r["id"])
            self.assertNotIn("NC", r["license"].upper(), r["id"])
            self.assertIn(r["id"].split("/", 1)[1], names, r["id"])
            for kind in r["kinds"]:
                reg = r["geometry"][kind]["region"]
                self.assertGreaterEqual(max(min(reg["half"]), reg["radius"]), pa_place.MIN_REGION, r["id"])
            if "container" in r["kinds"]:
                self.assertTrue(pa_place._valid_container_geometry(r["geometry"]["container"], r["size"]), r["id"])
            if "support" in r["kinds"]:
                en = " ".join(r["names"].get("en") or []).lower()
                for bad in ("ice cube", "open book", "spoon"):
                    self.assertNotIn(bad, en, r["id"])

        for bad_id in (
            "RoboDojo/Rigid/simready_container_jar_glass_black_a02/00000",
            "RoboDojo/Rigid/ph_container/00004",
            "RoboDojo/Rigid/palatial_bowl/00007",
            "RoboDojo/Rigid/palatial_drinking_glass/00005",
            "RoboDojo/Rigid/palatial_container/00020",
            "RoboDojo/Rigid/robocasa_basket/00012",
            "RoboDojo/Rigid/rfw_soup_bowl/00000",
        ):
            self.assertNotIn(bad_id, {r["id"] for r in recs})
            self.assertIn(bad_id, doc.get("left_out_r80", {}))

        for pfx in ("palatial_", "robocasa_", "simready_", "obja_", "gso_", "video2data_", "dex_"):
            self.assertTrue(any(r["cat"].startswith(pfx) for r in added), f"missing {pfx} in r80 receptacles")

        pick_r80 = pa_pick.load_pool(pa_pick.POOL_R80)
        r80_only_ids = {r["id"] for r in added}
        with tempfile.TemporaryDirectory() as tmp:
            tpal.fake_assets(tmp, pick_r80)
            fake_receptacle_assets(tmp, recs)
            for task in ("g1d_place_anything", "g1d_put_anything_in"):
                gen16 = place_lay.Generator(
                    task, tmp, pool=pick_r80, receptacles=recs, names=names, round_=f"{task}-r80-test"
                )
                gen19 = place_lay.Generator(
                    task,
                    tmp,
                    pool=pick_r80,
                    receptacles=recs,
                    names=names,
                    round_=f"{task}-wb19-r80-test",
                    wholebody=True,
                )
                # Every usable Release #80 object fits at least one R80 training receptacle
                self.assertEqual(len(gen16.order), len(gen16.pool), task)
                seen_recs = set()
                for i in range(15):
                    lay16 = gen16.layout("g1d", 2410, i)
                    lay19 = gen19.layout("g1d_shenzhen_lab", 2400, i)
                    self.assertIn("receptacle", {e["label"] for es in lay16["Rigid"].values() for e in es})
                    self.assertIn("wholebody", lay19["Generalization"])
                    seen_recs.add(lay19["Generalization"]["receptacle"])
                self.assertTrue(seen_recs & r80_only_ids, f"{task} should draw from newly added R80 receptacles")

        needs = needed_assets.needed(
            env_cfg="g1d_wb",
            task="g1d_place_anything",
            pools=[pa_pick.POOL_R80, pa_place.RECEPTACLES_R80],
        )
        self.assertTrue(any("palatial_cutting_board" in line for line in needs))
        self.assertTrue(any("simready_dishware_plate_a04" in line for line in needs))


if __name__ == "__main__":
    unittest.main()
