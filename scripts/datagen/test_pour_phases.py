"""CPU checks of the pour sub-task labels on synthetic episodes: python -m pytest scripts/datagen/test_pour_phases.py"""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.datagen import pour_phases as pp  # noqa: E402

N = 600


def ramp(n, at, length, a, b):
    x = np.full(n, float(a))
    x[at : at + length] = np.linspace(a, b, length)
    x[at + length :] = b
    return x


def episode(hang_deg=0.0, still=500, n=N):
    """Cup poses (source, target), gripper commands (left, right) and joints of a cup-to-cup pour: close 100, lift
    from 120, roll 200-260 to 100 deg and back by 350, down by 440, open 450 (left) / 455 (right)."""
    poses = np.zeros((n, 2, 7))
    poses[:, :, 3] = 1.0
    up, down = ramp(n, 120, 30, 0.0, 0.2), ramp(n, 400, 40, 0.0, -0.2)
    poses[:, 0, 2] = up + down
    poses[:, 1, 2] = ramp(n, 118, 30, 0.0, 0.15) + ramp(n, 405, 40, 0.0, -0.15)
    tilt = ramp(n, 125, 20, 0.0, hang_deg) + ramp(n, 200, 60, 0.0, 100.0 - hang_deg) + ramp(n, 290, 60, 0.0, -100.0)
    tilt += ramp(n, 400, 40, 0.0, hang_deg)  # the place sets a hanging cup back upright
    poses[:, 0, 3], poses[:, 0, 4] = np.cos(np.radians(tilt) / 2), np.sin(np.radians(tilt) / 2)
    grip = np.ones((n, 2))
    for j, opens in enumerate((450, 455)):
        grip[:, j] = ramp(n, 95, 5, 1.0, 0.0) + ramp(n, opens, 10, 0.0, 1.0)
    joints = np.tile(np.minimum(np.arange(n), still)[:, None] * 1e-3, (1, 14))
    return poses, grip, joints


class SegmentTest(unittest.TestCase):
    def test_sub_tasks_and_skills_in_order(self):
        subtask, left, right, (whole, hands) = pp.segment(*episode(), source_hand="left")
        bounds = dict(zip(pp.SUBTASKS, whole))
        self.assertEqual(bounds["grasp"], 98)  # first command below CLOSED
        self.assertLess(bounds["lift"], 130)
        self.assertTrue(200 <= bounds["pour"] <= 210 and 340 <= bounds["place"] <= 350, bounds)
        self.assertTrue(450 <= bounds["release"] <= 456 and bounds["hold"] == 501, bounds)
        self.assertEqual(list(np.unique(subtask)), list(range(len(pp.SUBTASKS))))
        self.assertTrue((np.diff(subtask) >= 0).all() and (np.diff(left) >= 0).all())
        during = bounds["pour"] + 20
        self.assertEqual(pp.SKILLS[left[during]], "pour")
        self.assertEqual(pp.SKILLS[right[during]], "present")
        self.assertLess(hands["left"][5], hands["right"][5])  # the left gripper opens first

    def test_a_cup_hanging_off_vertical_is_not_pouring(self):
        whole, _ = pp.events(*episode(hang_deg=12.0), source_hand="right")
        self.assertGreaterEqual(dict(zip(pp.SUBTASKS, whole))["pour"], 200)

    def test_a_cup_turned_in_the_grip_is_placed_once_it_goes_down(self):
        poses, grip, joints = episode()
        tilt = ramp(N, 200, 60, 0.0, 100.0) + ramp(N, 290, 60, 0.0, -60.0) + ramp(N, 460, 10, 0.0, -40.0)
        poses[:, 0, 3], poses[:, 0, 4] = np.cos(np.radians(tilt) / 2), np.sin(np.radians(tilt) / 2)
        bounds = dict(zip(pp.SUBTASKS, pp.events(poses, grip, joints, "left")[0]))
        self.assertTrue(400 < bounds["place"] < 420 < bounds["release"], bounds)  # 5 cm into the descent from 400

    def test_an_episode_cut_at_the_step_limit_has_no_hold(self):
        subtask, *_ = pp.segment(*episode(still=N), source_hand="left")
        self.assertNotIn(pp.SUBTASKS.index("hold"), subtask)
        self.assertEqual(pp.SUBTASKS[subtask[-1]], "retreat")

    def test_bounds_out_of_order_are_errors(self):
        poses, grip, joints = episode()
        never_lifted = poses.copy()
        never_lifted[:, :, 2] = 0.0
        with self.assertRaises(ValueError):
            pp.events(never_lifted, grip, joints, "left")
        released_mid_pour = grip.copy()
        released_mid_pour[230:, :] = 1.0
        with self.assertRaisesRegex(ValueError, "out of order"):
            pp.events(poses, released_mid_pour, joints, "left")

    def test_instructions_name_the_cups_beans_and_hands(self):
        gen = dict(
            hand="right",
            beans={"kind": "mung"},
            names={
                "zh": {"source_cup": "蓝色塑料杯", "target_cup": "透明量杯"},
                "en": {"source_cup": "the blue plastic cup", "target_cup": "the clear measuring cup"},
            },
        )
        text = pp.instructions(gen)
        self.assertEqual(text["pour"]["zh"], "把绿豆从蓝色塑料杯倒进透明量杯")
        self.assertEqual(
            text["grasp"]["en"],
            "Grasp the blue plastic cup with the right hand and the clear measuring cup with the left hand.",
        )
        self.assertEqual(set(text), set(pp.SUBTASKS))


class ExpertAgreementTest(unittest.TestCase):
    def setUp(self):
        _, left, right, _ = pp.segment(*episode(), source_hand="left")
        self.skills = np.stack([left, right], axis=1)

    def test_every_expert_step_is_one_skill(self):
        from scripts.g1d import cup_to_cup_phases as phases

        self.assertEqual(set(pp.EXPERT_SKILL), set(phases.C2C_PHASES))
        self.assertLessEqual(set(pp.EXPERT_SKILL.values()), set(pp.SKILLS))
        names = list(phases.C2C_PHASES)
        phase = np.array([[names.index(a), names.index(b)] for a, b in (("slide_in", "clear"), ("parked", "present"))])
        got = [[pp.SKILLS[k] for k in row] for row in pp.expert_skills(phase, names)]
        self.assertEqual(got, [["reach", "pour"], ["hold", "present"]])
        with self.assertRaisesRegex(ValueError, "without a skill"):
            pp.expert_skills(phase, ["hover", "wave"])

    def test_agreement_counts_frames_and_start_offsets(self):
        expert = self.skills.copy()
        pour = int(np.flatnonzero(expert[:, 0] == pp.SKILLS.index("pour"))[0])
        expert[pour : pour + 4, 0] = pp.SKILLS.index("lift")  # the expert's pour starts 4 frames after the label's
        result = pp.agreement(self.skills, expert)
        self.assertAlmostEqual(result["left"]["share"], 1 - 4 / N)
        self.assertEqual(result["right"]["share"], 1.0)
        self.assertEqual(result["left"]["start_offset"]["pour"], -4)
        self.assertEqual(result["left"]["start_offset"]["reach"], 0)
        n, same = result["left"]["by_skill"]["lift"]
        self.assertEqual(n - same, 4)
        self.assertNotIn("present", result["left"]["by_skill"])
        with self.assertRaises(ValueError):
            pp.agreement(self.skills[:-1], expert)

    def test_agree_reads_the_recorded_steps(self):
        import h5py

        from scripts.g1d import cup_to_cup_phases as phases

        names = list(phases.C2C_PHASES)
        first = {s: names.index(next(p for p, k in pp.EXPERT_SKILL.items() if k == s)) for s in pp.SKILLS}
        phase = np.vectorize(lambda k: first[pp.SKILLS[k]])(self.skills).astype(np.int8)
        poses, grip, joints = episode()
        cups = dict(source_cup="a", target_cup="b")
        gen = dict(hand="left", beans={"kind": "mung"}, names={"zh": cups, "en": cups})
        with tempfile.TemporaryDirectory() as tmp:
            run, layouts = Path(tmp) / "run", Path(tmp) / "layouts"
            (layouts / "g1d/11610").mkdir(parents=True)
            (layouts / "g1d/11610/g1d_pour_beans_plus_0.json").write_text(json.dumps(dict(Generalization=gen)))
            raw = run / "raw/seed11610"
            raw.mkdir(parents=True)
            quality = dict(accepted=True, frames=N, config_name="g1d", layout_seed=11610,
                           layout_file="g1d_pour_beans_plus_0.json", phases=names)  # fmt: skip
            (raw / "episode_0.json").write_text(json.dumps(quality))
            with h5py.File(raw / "episode_0.hdf5", "w") as f:
                f["privileged/cup_poses"], f["privileged/grip_command"], f["privileged/phase"] = poses, grip, phase
                for h, hand in enumerate(pp.HANDS):
                    f[f"action/{hand}_arm_joint_states"] = joints[:, 7 * h : 7 * h + 7]
            out = Path(tmp) / "agree.json"
            pp.agree(argparse.Namespace(run=[run], layouts=layouts, json=out))
            summary = json.loads(out.read_text())
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(summary["frames_agree"], {"left": 1.0, "right": 1.0})
        self.assertEqual(summary["start_offset"]["pour"]["median"], 0.0)


if __name__ == "__main__":
    unittest.main()
