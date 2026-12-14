"""CPU checks of scripts/datagen/early_abort.py and its use in collect.py: python -m pytest scripts/datagen"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import collect, early_abort, stage_attribution  # noqa: E402
from scripts.datagen.test_datagen import FakeEnv, Plugin  # noqa: E402
from scripts.dexhands.closed_loop_primitives import PrimitiveOutcome  # noqa: E402
from scripts.objects.test_cup_profile import straight_cup  # noqa: E402

UP = [1.0, 0.0, 0.0, 0.0]
A, B = np.array([-0.15, -0.33, 0.8]), np.array([0.15, -0.33, 0.8])  # cup roots, the straight cup's at its centre
DESK = 0.8 - 0.045  # the straight cup is 9 cm tall


class PourBeansPlusTests(unittest.TestCase):
    def setUp(self):
        self.cup = straight_cup()
        self.cups = {label: (self.cup, 1.0) for label in early_abort.LABELS}
        self.poses = np.array([[*A, *UP], [*B, *UP]])
        self.check = early_abort.PourBeansPlus(self.cups, self.poses, [0.8, 0.8], 0.02)
        self.beans = early_abort.cup_profile.column(self.cup, 50) + B

    def frames(self, beans, n, touched=False, moved=0.0):
        return [self.check(beans, self.poses, touched, moved) for _ in range(n)]

    def test_settled_beans_and_flying_beans_never_end_it(self):
        flying = self.beans.copy()
        flying[:5] = [0.0, -0.33, 0.95]  # mid-air between the cups, above the desk
        self.assertEqual(self.frames(self.beans, 50) + self.frames(flying, 50), [None] * 100)

    def test_a_bean_on_the_desk_away_from_both_cups_ends_it_after_persist_frames(self):
        spilled = self.beans.copy()
        spilled[0] = [0.0, -0.15, DESK + 0.003]
        self.assertEqual(self.frames(spilled, early_abort.PERSIST - 1), [None] * (early_abort.PERSIST - 1))
        self.assertEqual(self.check(spilled, self.poses, False, 0.0), "beans_lost")

    def test_partial_in_target_share_waits_until_budget_is_exceeded(self):
        # 50 beans at 0.95 require >= 47.5 -> 48 in B: 2 lost is recoverable, 3 lost is permanently doomed
        check = early_abort.PourBeansPlus(self.cups, self.poses, [0.8, 0.8], 0.02, in_target_share=0.95)
        two_lost = self.beans.copy()
        two_lost[:2] = [0.0, -0.15, DESK + 0.003]
        self.assertEqual([check(two_lost, self.poses, False, 0.0) for _ in range(30)], [None] * 30)
        three_lost = two_lost.copy()
        three_lost[2] = [0.0, -0.15, DESK + 0.003]
        self.assertEqual(
            [check(three_lost, self.poses, False, 0.0) for _ in range(early_abort.PERSIST - 1)],
            [None] * (early_abort.PERSIST - 1),
        )
        self.assertEqual(check(three_lost, self.poses, False, 0.0), "beans_lost")

    def test_the_lost_count_restarts_when_the_bean_leaves_the_desk(self):
        spilled = self.beans.copy()
        spilled[0] = [0.0, -0.15, DESK + 0.003]
        self.frames(spilled, early_abort.PERSIST - 1)
        self.assertIsNone(self.check(self.beans, self.poses, False, 0.0))
        self.assertEqual(self.frames(spilled, early_abort.PERSIST - 1), [None] * (early_abort.PERSIST - 1))

    def test_a_bean_on_the_desk_next_to_a_cup_or_its_place_does_not_end_it(self):
        beside = self.beans.copy()
        beside[0] = B + [0.05, 0.0, DESK + 0.003 - B[2]]  # against B's wall
        self.assertEqual(self.frames(beside, 3 * early_abort.PERSIST), [None] * 3 * early_abort.PERSIST)
        lifted = self.poses.copy()
        lifted[1, :3] = [0.0, -0.2, 1.0]  # B up in the air: its place on the desk is still near the bean
        self.assertIsNone([self.check(beside, lifted, False, 0.0) for _ in range(3 * early_abort.PERSIST)][-1])

    def test_touching_and_a_moved_distractor_end_it_at_once(self):
        self.assertEqual(self.check(self.beans, self.poses, True, 0.0), "touched")
        self.assertEqual(self.check(self.beans, self.poses, False, 0.03), "distractor_moved")
        self.assertIsNone(self.check(self.beans, self.poses, False, 0.02))

    def test_replay_finds_the_frame_a_recorded_episode_would_end_at(self):
        n = 40
        particles = np.tile(self.beans, (n, 1, 1))
        particles[10:, 0] = [0.0, -0.15, DESK + 0.003]
        quality = dict(
            cups={label: {"cavity": self.cup, "scale": 1.0} for label in early_abort.LABELS},
            start_z=[0.8, 0.8],
            moved_limit_m=0.02,
        )
        privileged = dict(
            particles=particles,
            cup_poses=np.tile(self.poses, (n, 1, 1)),
            distractor_poses=np.zeros((n, 0, 7)),
            distractor_poses_start=np.zeros((0, 7)),
        )
        self.assertEqual(early_abort.replay(quality, privileged), (10 + early_abort.PERSIST, "beans_lost"))
        privileged["particles"] = np.tile(self.beans, (n, 1, 1))
        self.assertIsNone(early_abort.replay(quality, privileged))
        touching = privileged["cup_poses"].copy()
        touching[7, 0, :3] = B - [0.069, 0, 0]
        self.assertEqual(early_abort.replay(quality, dict(privileged, cup_poses=touching)), (8, "touched"))


class CollectTests(unittest.TestCase):
    def record(self, doomed, early=True, to_end=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "layout.json").write_text("{}")
            env, plugin = FakeEnv(root / "layout.json"), Plugin()
            plugin.RECORD_TO_END = to_end
            cfg = dict(env_cfg="cfg", fps=30, revision=None, trajectory=False, early_abort=early)
            with patch.object(early_abort, "for_episode", return_value=doomed) as hook:
                collect.record_episode(env, plugin, root, cfg)
            return json.loads((root / "episode_000003.json").read_text()), len(env.actions), hook.called

    def test_a_doomed_episode_ends_rejected_with_its_reason(self):
        quality, actions, _ = self.record(lambda ep: "touched")
        self.assertEqual((quality["accepted"], quality["frames"], actions), (False, 1, 1))
        self.assertEqual(quality["aborted"], dict(reason="touched", frame=1))

    def test_an_episode_nothing_dooms_is_recorded_as_without_the_checks(self):
        plain, _, _ = self.record(None)
        checked, _, _ = self.record(lambda ep: None)
        off, _, called = self.record(lambda ep: "touched", early=False)
        self.assertFalse(called)
        self.assertEqual(plain, checked)
        self.assertEqual(plain, off)
        self.assertEqual((plain["accepted"], plain["frames"]), (True, 7))
        self.assertNotIn("aborted", plain)

    def test_a_frame_that_passes_the_acceptance_is_never_ended(self):
        # the fake plugin settles from its third step on: a check that fires from then on must not end it
        quality, _, _ = self.record(lambda ep: "beans_lost" if ep.steps >= 3 else None)
        self.assertEqual((quality["accepted"], quality["frames"]), (True, 7))
        self.assertNotIn("aborted", quality)


class XAnythingEarlyAbortTests(unittest.TestCase):
    def setUp(self):
        self.labels = ["distractor_0", "receptacle", "target"]
        self.start = np.array(
            [
                [-0.2, -0.3, 0.75, 1.0, 0.0, 0.0, 0.0],
                [0.15, -0.3, 0.75, 1.0, 0.0, 0.0, 0.0],
                [-0.1, -0.3, 0.75, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )

    def test_handover_sticky_flags_abort_immediately(self):
        check = early_abort.HandoverAnything(self.labels, self.start)
        self.assertIsNone(check(self.start))
        self.assertEqual(check(self.start, wrong=True), "wrong_hand")
        self.assertEqual(check(self.start, clash=True), "clash")
        self.assertEqual(check(self.start, dropped=True), "dropped")

    def test_handover_receptacle_and_distractor_require_persistence(self):
        check = early_abort.HandoverAnything(self.labels, self.start, persist=3)
        moved_rec = self.start.copy()
        moved_rec[1, 0] += 0.10  # pushed receptacle
        self.assertIsNone(check(moved_rec))
        self.assertIsNone(check(moved_rec))
        self.assertIsNone(check(self.start))  # transient bump resets counter
        self.assertIsNone(check(moved_rec))
        self.assertIsNone(check(moved_rec))
        self.assertEqual(check(moved_rec), "receptacle_moved")

        check2 = early_abort.HandoverAnything(self.labels, self.start, persist=2)
        moved_dist = self.start.copy()
        moved_dist[0, 0] += 0.10  # >= ABORT_STAY (0.08)
        self.assertIsNone(check2(moved_dist))
        self.assertEqual(check2(moved_dist), "distractor_moved")

    def test_pick_grasp_retry_cap_and_distractor_moved(self):
        labels = ["distractor_0", "target"]
        start = self.start[[0, 2], :3]
        poses = self.start[[0, 2]]
        check = early_abort.PickAnything(labels, start, max_grasp_tries=2, persist=2)
        self.assertIsNone(check(poses, []))
        self.assertIsNone(check(poses, [dict(attempt=0, result="shut on nothing (0.01)")]))
        self.assertIsNone(check(poses, [dict(attempt=0, result="shut on nothing (0.01)"), dict(attempt=1)]))
        self.assertIsNone(
            check(poses, [dict(attempt=0, result="shut on nothing (0.01)"), dict(attempt=1, result="held")])
        )
        self.assertEqual(
            check(
                poses,
                [
                    dict(attempt=0, result="shut on nothing (0.01)"),
                    dict(attempt=1, result="did not rise (5 mm, jaw 0.10)"),
                ],
            ),
            "grasp_retry_cap",
        )
        # 3rd attempt started even if 1st held and dropped
        self.assertEqual(
            check(poses, [dict(attempt=0, result="held"), dict(attempt=1, result="held"), dict(attempt=2)]),
            "grasp_retry_cap",
        )
        moved_dist = poses.copy()
        moved_dist[0, 2] -= 0.06  # fallen below start - ABORT_FALL_Z
        self.assertIsNone(check(moved_dist, []))
        self.assertEqual(check(moved_dist, []), "distractor_moved")

    def test_place_and_put_grasp_retry_cap_receptacle_and_distractor(self):
        check = early_abort.PlaceAnything(self.labels, self.start, max_grasp_tries=2, persist=2, tilt_persist=3)
        self.assertIsNone(check(self.start, [dict(attempt=0, result="grip missed")]))
        self.assertEqual(
            check(self.start, [dict(attempt=0, result="grip missed"), dict(attempt=1, result="did not rise")]),
            "grasp_retry_cap",
        )
        # Brief rocking / moderate tilt (< 75 deg) must not false-abort
        rocked = self.start.copy()
        rocked[1, 3:] = [0.9659, 0.2588, 0.0, 0.0]  # ~30 deg tilt
        for _ in range(10):
            self.assertIsNone(check(rocked, []))
        tipped_rec = self.start.copy()
        tipped_rec[1, 3:] = [0.7071, 0.7071, 0.0, 0.0]  # 90 deg tilt
        self.assertIsNone(check(tipped_rec, []))
        self.assertIsNone(check(tipped_rec, []))
        self.assertEqual(check(tipped_rec, []), "receptacle_moved")

    def test_default_pick_and_place_do_not_false_abort_on_third_grasp_or_regrasp(self):
        # GraspRobot.GRASP_TRIES=3 and place_v42.PLACE_REGRASPS=1 legitimately produce accepted episodes on try 3.
        third_try_ok = [
            dict(attempt=0, result="grip missed (77 mm beside the target, -2 mm high)"),
            dict(attempt=1, result="grip missed (251 mm beside the target, 248 mm high)"),
            dict(attempt=2, result="held"),
        ]
        regrasp_ok = [dict(attempt=0, result="held"), dict(attempt=1, result="held"), dict(attempt=2)]
        pick_check = early_abort.PickAnything(["distractor_0", "target"], self.start[[0, 2], :3])
        place_check = early_abort.PlaceAnything(self.labels, self.start)
        self.assertIsNone(pick_check(self.start[[0, 2]], third_try_ok))
        self.assertIsNone(place_check(self.start, third_try_ok))
        self.assertIsNone(place_check(self.start, regrasp_ok))

    def test_for_episode_wires_all_x_anything_plugins(self):
        from types import ModuleType, SimpleNamespace

        for mod_name in (*early_abort.PICK, *early_abort.PLACE, *early_abort.HANDOVER):
            mod = ModuleType(mod_name)
            is_pick = mod_name in early_abort.PICK
            base_poses = self.start[[0, 2]] if is_pick else self.start
            ep = SimpleNamespace(
                labels=["distractor_0", "target"] if is_pick else self.labels,
                meta=dict(start=(self.start[[0, 2], :3] if is_pick else self.start).tolist()),
                history=dict(object_poses=[base_poses]),
                env=SimpleNamespace(grasp_attempts=[]),
                tracker=SimpleNamespace(wrong=False, clash=True, dropped=False),
            )
            fn = early_abort.for_episode(mod, ep)
            self.assertIsNotNone(fn, mod_name)
            if mod_name in early_abort.HANDOVER:
                self.assertEqual(fn(ep), "clash")
            else:
                self.assertIsNone(fn(ep))
                # Two failed grasp attempts must NOT false-abort (3rd try can still succeed)
                ep.env.grasp_attempts = [dict(result="miss"), dict(result="miss")]
                self.assertIsNone(fn(ep))
                # Sustained unrecoverable distractor displacement must abort after PERSIST frames
                moved = base_poses.copy()
                moved[0, 0] += early_abort.ABORT_STAY + 0.02
                ep.history["object_poses"].append(moved)
                for _ in range(early_abort.PERSIST - 1):
                    self.assertIsNone(fn(ep))
                self.assertEqual(fn(ep), "distractor_moved")

    def test_scan_one_replays_x_anything_from_npz_privileged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sidecar = root / "episode_000000.json"
            n = 25
            poses = np.tile(self.start, (n, 1, 1))
            poses[5:, 0, 0] += 0.10  # distractor moved >= ABORT_STAY from frame 5 onward
            quality = dict(
                task="g1d_place_anything",
                accepted=False,
                frames=n,
                labels=self.labels,
                start=self.start.tolist(),
            )
            sidecar.write_text(json.dumps(quality))
            collect.write_privileged(sidecar.with_suffix(".npz"), dict(object_poses=poses))
            row = early_abort.scan_one(sidecar)
        self.assertEqual(row["abort_reason"], "distractor_moved")
        self.assertEqual(row["abort_frame"], 5 + early_abort.PERSIST)

    def test_sort_anything_receptacle_moved_and_item_fallen(self):
        labels = ["item_0", "item_1", "rec_0", "rec_1"]
        items = [("item_0", "rec_0"), ("item_1", "rec_1")]
        receptacles = {"rec_0": {"kind": "support"}, "rec_1": {"kind": "container"}}
        start = np.array(
            [
                [-0.15, -0.30, 0.78, 1.0, 0.0, 0.0, 0.0],
                [0.15, -0.30, 0.78, 1.0, 0.0, 0.0, 0.0],
                [-0.15, -0.45, 0.75, 1.0, 0.0, 0.0, 0.0],
                [0.15, -0.45, 0.75, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        check = early_abort.SortAnything(labels, items, receptacles, start, persist=3)
        self.assertIsNone(check(start))
        moved_rec = start.copy()
        moved_rec[2, 0] += 0.10
        self.assertIsNone(check(moved_rec))
        self.assertIsNone(check(moved_rec))
        self.assertIsNone(check(start))  # resets counter
        self.assertIsNone(check(moved_rec))
        self.assertIsNone(check(moved_rec))
        self.assertEqual(check(moved_rec), "receptacle_moved")

        check2 = early_abort.SortAnything(labels, items, receptacles, start, persist=3)
        # Tall item tipping onto the desk (z drops 8 cm) must NOT false-abort
        tipped_on_desk = start.copy()
        tipped_on_desk[1, 2] -= 0.08
        for _ in range(10):
            self.assertIsNone(check2(tipped_on_desk))
        fallen = start.copy()
        fallen[1, 2] -= 0.25  # off the desk (below min(start_z) - 0.15)
        self.assertIsNone(check2(fallen))
        self.assertIsNone(check2(fallen))
        self.assertIsNone(check2(start))  # resets counter
        self.assertIsNone(check2(fallen))
        self.assertIsNone(check2(fallen))
        self.assertEqual(check2(fallen), "item_fallen")

    def test_for_episode_and_scan_one_wire_sort_anything(self):
        from types import ModuleType, SimpleNamespace

        labels = ["item_0", "rec_0"]
        items = [["item_0", "rec_0"]]
        receptacles = {"rec_0": {"kind": "support"}}
        start = np.array(
            [[-0.1, -0.3, 0.78, 1.0, 0.0, 0.0, 0.0], [0.1, -0.4, 0.75, 1.0, 0.0, 0.0, 0.0]],
            dtype=float,
        )
        for mod_name in early_abort.SORT:
            mod = ModuleType(mod_name)
            ep = SimpleNamespace(
                labels=labels,
                meta=dict(items=items, receptacles=receptacles, start=start.tolist()),
                history=dict(object_poses=[start]),
            )
            fn = early_abort.for_episode(mod, ep)
            self.assertIsNotNone(fn, mod_name)
            self.assertIsNone(fn(ep))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sidecar = root / "episode_000000.json"
            n = 25
            poses = np.tile(start, (n, 1, 1))
            poses[4:, 0, 2] -= 0.25  # item fell off desk from frame 4 onward
            quality = dict(
                task="g1d_sort_anything",
                accepted=False,
                frames=n,
                labels=labels,
                items=items,
                receptacles=receptacles,
                start=start.tolist(),
            )
            sidecar.write_text(json.dumps(quality))
            collect.write_privileged(sidecar.with_suffix(".npz"), dict(object_poses=poses))
            row = early_abort.scan_one(sidecar)
        self.assertEqual(row["abort_reason"], "item_fallen")
        self.assertEqual(row["abort_frame"], 4 + early_abort.PERSIST)

    def test_for_episode_wires_pick_anything_sharpa_wave(self):
        from types import ModuleType, SimpleNamespace

        mod_name = "scripts.datagen.plugins.g1d_pick_anything_sharpa_wave"
        self.assertIn(mod_name, early_abort.PICK)
        mod = ModuleType(mod_name)
        moved = self.start.copy()
        moved[0, 0] += early_abort.ABORT_STAY + 0.01  # distractor pushed past threshold
        ep = SimpleNamespace(
            labels=self.labels,
            meta=dict(start=self.start.tolist()),
            history=dict(object_poses=[moved]),
            env=SimpleNamespace(),
        )
        fn = early_abort.for_episode(mod, ep)
        self.assertIsNotNone(fn)
        for _ in range(early_abort.PERSIST - 1):
            self.assertIsNone(fn(ep))
        self.assertEqual(fn(ep), "distractor_moved")


class DexHandEarlyAbortTests(unittest.TestCase):
    def test_monitor_never_false_aborts_on_recoverable_single_attempt(self):
        mon = early_abort.DexHandStageMonitor()
        for code in ("E_NO_CONTACT", "E_FINGERTIP_MISS", "E_LOW_OPPOSITION", "E_ONSET_EARLY_COLLISION"):
            out = PrimitiveOutcome(ok=False, stage="close_contact", code=code, steps_used=1)
            self.assertIsNone(mon([out], retry_exhausted=False))
        # Recovery succeeds cleanly
        ok_out = PrimitiveOutcome(ok=True, stage="close_contact", code="E_OK", steps_used=1)
        self.assertIsNone(mon([ok_out], retry_exhausted=False))

    def test_monitor_aborts_on_terminal_codes_and_exhausted_retries(self):
        for code in ("E_OBJECT_TOPPLED", "E_PREGRASP_COLLISION", "E_TIMEOUT"):
            mon = early_abort.DexHandStageMonitor()
            out = PrimitiveOutcome(ok=False, stage="descend", code=code, steps_used=1)
            self.assertEqual(mon([out], retry_exhausted=False), f"descend:{code}")
            summary = mon.attribution_summary()
            self.assertEqual(summary["abort_stage"], "descend")
            self.assertEqual(summary["abort_code"], code)

        for stage, code in (("descend", "E_IK_UNREACHABLE"), ("close_contact", "E_NO_CONTACT")):
            mon2 = early_abort.DexHandStageMonitor()
            rec_out = PrimitiveOutcome(ok=False, stage=stage, code=code, steps_used=2)
            self.assertIsNone(mon2([rec_out], retry_exhausted=False))
            self.assertEqual(mon2([rec_out], retry_exhausted=True), f"{stage}:{code}")

    def test_monitor_incremental_history_single_items_noncumulative_and_cumulative_lists(self):
        # 1. Sequential single PrimitiveOutcome / dict calls append every item
        mon_single = early_abort.DexHandStageMonitor()
        o1 = PrimitiveOutcome(ok=True, stage="pre_shape", code="E_OK", steps_used=1)
        o2 = PrimitiveOutcome(ok=False, stage="close_contact", code="E_NO_CONTACT", steps_used=2)
        o3 = PrimitiveOutcome(ok=False, stage="descend", code="E_OBJECT_TOPPLED", steps_used=3)
        self.assertIsNone(mon_single(o1))
        self.assertIsNone(mon_single(o2.to_dict()))
        self.assertEqual(mon_single(o3), "descend:E_OBJECT_TOPPLED")
        summary = mon_single.attribution_summary()
        self.assertEqual(len(summary["outcomes"]), 3)
        self.assertEqual([o["code"] for o in summary["outcomes"]], ["E_OK", "E_NO_CONTACT", "E_OBJECT_TOPPLED"])

        # 2. Sequential 1-element non-cumulative lists append every distinct item
        mon_list = early_abort.DexHandStageMonitor()
        self.assertIsNone(mon_list([o1]))
        self.assertIsNone(mon_list([o2]))
        self.assertEqual(mon_list([o3]), "descend:E_OBJECT_TOPPLED")
        self.assertEqual(
            [o["stage"] for o in mon_list.attribution_summary()["outcomes"]],
            ["pre_shape", "close_contact", "descend"],
        )

        # 3. Growing cumulative lists do not duplicate prefix entries
        mon_cum = early_abort.DexHandStageMonitor()
        self.assertIsNone(mon_cum([o1]))
        self.assertIsNone(mon_cum([o1, o2]))
        self.assertIsNone(mon_cum([o1, o2]))  # unchanged snapshot
        self.assertEqual(mon_cum([o1, o2, o3]), "descend:E_OBJECT_TOPPLED")
        self.assertEqual(
            [o["stage"] for o in mon_cum.attribution_summary()["outcomes"]],
            ["pre_shape", "close_contact", "descend"],
        )

    def test_build_episode_stage_attribution_merges_newer_lift_outcome(self):
        from types import SimpleNamespace

        mon = early_abort.DexHandStageMonitor()
        stages_5 = ("pre_shape", "approach", "descend", "close_contact", "verify_hold")
        outcomes_5 = [PrimitiveOutcome(ok=True, stage=s, code="E_OK", steps_used=5) for s in stages_5]
        self.assertIsNone(mon(outcomes_5))

        # Simulate accepted=True where doomed() paused after stable >= 1 and _gen.close() appended lift:E_OK
        outcomes_6 = outcomes_5 + [PrimitiveOutcome(ok=True, stage="lift", code="E_OK", steps_used=12)]
        ep = SimpleNamespace(
            dexhand_stage_monitor=mon,
            dexhand_stage_outcomes=outcomes_6,
            stage_runner=SimpleNamespace(
                stages_ordered=("pre_shape", "approach", "descend", "close_contact", "verify_hold", "lift"),
                ok=True,
                terminal_code="E_OK",
            ),
        )
        attr = early_abort.build_episode_stage_attribution(ep)
        self.assertEqual(len(attr["outcomes"]), 6)
        self.assertEqual([o["stage"] for o in attr["outcomes"]], [*stages_5, "lift"])
        self.assertEqual(attr["outcomes"][-1]["code"], "E_OK")
        self.assertEqual(attr["stage_counts"]["lift"], 1)
        self.assertIsNone(attr["abort_stage"])
        self.assertIsNone(attr["abort_code"])

        # Fallback to runner.history when raw dexhand_stage_outcomes is empty
        ep_runner_hist = SimpleNamespace(
            dexhand_stage_monitor=mon,
            dexhand_stage_outcomes=[],
            stage_runner=SimpleNamespace(
                stages_ordered=("pre_shape", "approach", "descend", "close_contact", "verify_hold", "lift"),
                ok=True,
                terminal_code="E_OK",
                history=outcomes_6,
            ),
        )
        attr_hist = early_abort.build_episode_stage_attribution(ep_runner_hist)
        self.assertEqual(len(attr_hist["outcomes"]), 6)
        self.assertEqual(attr_hist["outcomes"][-1]["stage"], "lift")
        self.assertEqual(attr_hist["stage_counts"]["lift"], 1)

    def test_for_episode_opt_in_and_collect_integration(self):
        from types import ModuleType, SimpleNamespace

        # Legacy PICK episode without dexhand telemetry keeps exact legacy behavior
        legacy_mod = ModuleType("scripts.datagen.plugins.g1d_pick_anything_sharpa_wave")
        start = np.array([[-0.2, -0.3, 0.75, 1, 0, 0, 0], [-0.1, -0.3, 0.75, 1, 0, 0, 0]], dtype=float)
        ep_legacy = SimpleNamespace(
            labels=["distractor_0", "target"],
            meta=dict(start=start.tolist()),
            history=dict(object_poses=[start]),
            env=SimpleNamespace(),
        )
        fn_legacy = early_abort.for_episode(legacy_mod, ep_legacy)
        self.assertIsNone(fn_legacy(ep_legacy))
        self.assertFalse(hasattr(ep_legacy, "dexhand_stage_monitor"))

        # Opt-in episode with dexhand_stage_outcomes wires DexHandStageMonitor
        ep_dex = SimpleNamespace(
            labels=["distractor_0", "target"],
            meta=dict(start=start.tolist()),
            history=dict(object_poses=[start]),
            env=SimpleNamespace(),
            dexhand_stage_outcomes=[PrimitiveOutcome(ok=False, stage="descend", code="E_NO_CONTACT", steps_used=1)],
            dexhand_retry_exhausted=False,
        )
        fn_dex = early_abort.for_episode(legacy_mod, ep_dex)
        self.assertIsNone(fn_dex(ep_dex))  # recoverable attempt does not abort
        ep_dex.dexhand_stage_outcomes.append(
            PrimitiveOutcome(ok=False, stage="descend", code="E_OBJECT_TOPPLED", steps_used=1)
        )
        self.assertEqual(fn_dex(ep_dex), "descend:E_OBJECT_TOPPLED")

        # for_episode reads retry_exhausted from both ep.dexhand_retry_exhausted and ep.env._dexhand_retry_exhausted
        ep_env_retry = SimpleNamespace(
            labels=["distractor_0", "target"],
            meta=dict(start=start.tolist()),
            history=dict(object_poses=[start]),
            env=SimpleNamespace(_dexhand_retry_exhausted=False),
            dexhand_stage_outcomes=[PrimitiveOutcome(ok=False, stage="descend", code="E_IK_UNREACHABLE", steps_used=1)],
        )
        fn_env_retry = early_abort.for_episode(legacy_mod, ep_env_retry)
        self.assertIsNone(fn_env_retry(ep_env_retry))
        ep_env_retry.env._dexhand_retry_exhausted = True
        self.assertEqual(fn_env_retry(ep_env_retry), "descend:E_IK_UNREACHABLE")

        # End-to-end collect.record_episode with terminal exhausted dexhand outcome
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "layout.json").write_text("{}")
            env, plugin = FakeEnv(root / "layout.json"), Plugin()
            ep_mod = SimpleNamespace(
                env=SimpleNamespace(_dexhand_retry_exhausted=False),
                dexhand_stage_outcomes=[PrimitiveOutcome(ok=False, stage="approach", code="E_IK_UNREACHABLE")],
            )
            checker = early_abort.for_episode(plugin, ep_mod)
            self.assertIsNone(checker(ep_mod))
            ep_mod.env._dexhand_retry_exhausted = True

            def _doomed_on_frame(_ep):
                return checker(ep_mod)

            cfg = dict(env_cfg="cfg", fps=30, revision=None, trajectory=False, early_abort=True)
            with patch.object(early_abort, "for_episode", return_value=_doomed_on_frame):
                collect.record_episode(env, plugin, root, cfg)
            quality = json.loads((root / "episode_000003.json").read_text())
            self.assertFalse(quality["accepted"])
            self.assertEqual(quality["aborted"], dict(reason="approach:E_IK_UNREACHABLE", frame=1))


class StageAttributionTests(unittest.TestCase):
    def _make_record(self, ep_id: str, stage_ok: dict[str, str | None], accepted: bool, steps: int = 20):
        stages = ("pre_shape", "approach", "close_contact", "lift")
        outcomes = {}
        for st in stages:
            err = stage_ok.get(st)
            outcomes[st] = {
                "ok": err is None,
                "stage": st,
                "code": "E_OK" if err is None else err,
                "steps_used": 5,
            }
        return stage_attribution.EpisodeStageRecord(
            episode_id=ep_id,
            task="g1d_pick_anything",
            hand_name="sharpa_wave",
            accepted=accepted,
            stages_ordered=stages,
            outcomes=outcomes,
            steps_used=steps,
            step_budget=100,
        )

    def test_pyrua_factorization_zero_div_and_bottleneck_ranking(self):
        # 4 episodes:
        # ep1, ep2: all 4 stages pass, accepted=True
        # ep3: fails at close_contact (E_NO_CONTACT)
        # ep4: fails at approach (E_IK_UNREACHABLE)
        records = [
            self._make_record("ep1", {}, True, steps=20),
            self._make_record("ep2", {}, True, steps=20),
            self._make_record("ep3", {"close_contact": "E_NO_CONTACT"}, False, steps=15),
            self._make_record("ep4", {"approach": "E_IK_UNREACHABLE"}, False, steps=10),
        ]
        rep = stage_attribution.analyze_stage_funnel(records)
        self.assertEqual(rep.total_episodes, 4)
        self.assertEqual(rep.accepted_episodes, 2)
        self.assertAlmostEqual(rep.overall_sr, 0.5)
        self.assertAlmostEqual(rep.overall_sr, rep.tail_conditional_s * rep.product_r_k, places=9)

        by_stage = {r.stage: r for r in rep.stages}
        self.assertEqual(by_stage["pre_shape"].entered, 4)
        self.assertAlmostEqual(by_stage["pre_shape"].r_k, 1.0)
        self.assertAlmostEqual(by_stage["approach"].r_k, 3 / 4)
        self.assertAlmostEqual(by_stage["close_contact"].r_k, 2 / 3)
        self.assertEqual(by_stage["close_contact"].failure_code_hist, {"E_NO_CONTACT": 1})
        self.assertAlmostEqual(by_stage["close_contact"].mean_budget_left, 85.0)
        self.assertEqual(rep.bottleneck_stage, "close_contact")
        self.assertEqual(rep.first_missed_counts["approach"], 1)
        self.assertEqual(rep.first_missed_counts["close_contact"], 1)

        # Zero-entry stage (0/0 -> r_k == 0.0)
        zero_records = [self._make_record("epz", {"pre_shape": "E_PREGRASP_COLLISION"}, False)]
        z_rep = stage_attribution.analyze_stage_funnel(zero_records)
        self.assertEqual(z_rep.stages[1].entered, 0)
        self.assertEqual(z_rep.stages[1].r_k, 0.0)

    def test_sidecar_loading_ab_gate_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_dir = root / "base"
            cand_dir = root / "cand"
            base_dir.mkdir()
            cand_dir.mkdir()

            base_sidecar = {
                "episode_id": "b0",
                "task": "g1d_pick_anything",
                "hand_name": "sharpa_wave",
                "accepted": False,
                "stages_ordered": ["pre_shape", "close_contact"],
                "stage_outcomes": {
                    "pre_shape": {"ok": True, "stage": "pre_shape", "code": "E_OK", "steps_used": 2},
                    "close_contact": {"ok": False, "stage": "close_contact", "code": "E_NO_CONTACT", "steps_used": 4},
                },
                "frames": 6,
                "step_lim": 50,
            }
            cand_sidecar = {
                "episode_id": "c0",
                "task": "g1d_pick_anything",
                "hand_name": "sharpa_wave",
                "accepted": True,
                "stages_ordered": ["pre_shape", "close_contact"],
                "stage_outcomes": {
                    "pre_shape": {"ok": True, "stage": "pre_shape", "code": "E_OK", "steps_used": 2},
                    "close_contact": {"ok": True, "stage": "close_contact", "code": "E_OK", "steps_used": 4},
                },
                "frames": 6,
                "step_lim": 50,
            }
            (base_dir / "ep0.json").write_text(json.dumps(base_sidecar))
            (cand_dir / "ep0.json").write_text(json.dumps(cand_sidecar))

            out_json = root / "report.json"
            out_md = root / "report.md"
            rc = stage_attribution.main(
                [
                    "--inputs",
                    str(cand_dir / "*.json"),
                    "--compare-baseline",
                    str(base_dir / "*.json"),
                    "--out",
                    str(out_json),
                    "--md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text())
            self.assertTrue(payload["ab_comparison"]["promote"])
            self.assertAlmostEqual(payload["ab_comparison"]["delta_sr"], 1.0)
            self.assertIn("Stage-Funnel Attribution Report", out_md.read_text())

    def test_nonfinite_steps_and_budget_guarded_without_nan_or_warning(self):
        import math

        sidecar = {
            "episode_id": "nan_ep",
            "task": "g1d_pick_anything",
            "hand_name": "sharpa_wave",
            "accepted": False,
            "stages_ordered": ["pre_shape", "close_contact"],
            "stage_outcomes": {
                "pre_shape": {"ok": True, "stage": "pre_shape", "code": "E_OK", "steps_used": float("nan")},
                "close_contact": {
                    "ok": False,
                    "stage": "close_contact",
                    "code": "E_NO_CONTACT",
                    "steps_used": float("inf"),
                },
            },
            "steps_used": float("nan"),
            "step_budget": float("inf"),
        }
        rec = stage_attribution.episode_record_from_sidecar(sidecar)
        rep = stage_attribution.analyze_stage_funnel([rec])
        for row in rep.stages:
            self.assertTrue(math.isfinite(row.mean_steps_used))
            self.assertTrue(math.isfinite(row.mean_budget_left))


if __name__ == "__main__":
    unittest.main()
