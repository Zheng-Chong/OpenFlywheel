"""Tests for scripts/datagen/paired_ab_compare.py."""

from __future__ import annotations

import json

import pytest

from scripts.datagen import paired_ab_compare as pac


def _episode(root, unit, i, *, task, accepted, abort=None, violations=(), jerk=700.0):
    path = root / unit / "raw" / "seed100" / f"episode_{i:06d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            dict(
                task=task,
                layout_sha256=f"{task}-{i}",
                layout_id=i,
                accepted=accepted,
                frames=400,
                stage_attribution=dict(abort_stage=abort, abort_code="E_X" if abort else None),
                motion=dict(arms={"left": {"cmd_jerk_max": jerk}}, violations=list(violations), twitch=[]),
            )
        )
    )


def test_mcnemar_exact():
    assert pac.mcnemar_p(10, 10) == 1.0
    assert pac.mcnemar_p(0, 0) == 1.0
    assert pac.mcnemar_p(5, 2) == pytest.approx(2 * (1 + 7 + 21) / 128)


def test_compare_pairs_by_task_and_layout(tmp_path, capsys):
    a, b = tmp_path / "legacy", tmp_path / "humanlike"
    # pick: layout 0 both, 1 legacy only, 2 humanlike only, 3 neither; b has an extra unpaired layout 4
    for i, (ok_a, ok_b) in enumerate([(True, True), (True, False), (False, True), (False, False)]):
        _episode(a, "pick-1", i, task="pick", accepted=ok_a, abort=None if ok_a else "lift")
        _episode(b, "pick-1", i, task="pick", accepted=ok_b, abort=None if ok_b else "lift", jerk=600.0)
    _episode(b, "pick-1", 4, task="pick", accepted=True, violations=["left: command 3.2 rad/s > 3.0"])
    _episode(a, "place-1", 0, task="place", accepted=False)
    _episode(b, "place-1", 0, task="place", accepted=True)

    out = tmp_path / "report.json"
    assert pac.main(["--a", f"legacy={a}", "--b", f"humanlike={b}", "--json", str(out)]) == 0
    report = json.loads(out.read_text())["tasks"]
    pick = report["pick"]
    assert pick["paired"] == dict(layouts=4, both=1, a_only=1, b_only=1, neither=1, mcnemar_p=1.0)
    assert pick["a"]["recorded"] == 4 and pick["b"]["recorded"] == 5
    assert pick["b"]["violation_episodes"] == 1
    assert pick["a"]["outcomes"] == {"accepted": 2, "lift:E_X": 2}
    assert pick["b"]["cmd_jerk_max_median"] == 600.0
    assert report["ALL"]["paired"]["layouts"] == 5 and report["ALL"]["paired"]["b_only"] == 2
    assert "humanlike_only=1" in capsys.readouterr().out


def test_missing_arm_is_an_error(tmp_path):
    (tmp_path / "a").mkdir()
    _episode(tmp_path / "b", "u", 0, task="pick", accepted=True)
    assert pac.main(["--a", f"x={tmp_path / 'a'}", "--b", f"y={tmp_path / 'b'}"]) == 2
