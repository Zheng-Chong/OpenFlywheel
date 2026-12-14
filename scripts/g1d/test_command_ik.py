"""CPU tests of scripts/g1d/command_ik.py's URDF chain (the GPU side runs in Isaac Sim)."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.g1d import command_ik  # noqa: E402

AXES = ["0 1 0", "1 0 0", "0 0 1", "0 1 0", "1 0 0", "0 1 0", "0 0 1"]


def urdf(tmp_path):
    links = ["torso", *[f"l{i}" for i in range(7)], "flange", "tip"]
    joints = []
    for i in range(7):
        joints.append(
            f'<joint name="j{i}" type="revolute"><parent link="{links[i]}"/><child link="{links[i + 1]}"/>'
            f'<origin xyz="0.02 {0.05 * (i % 2)} -0.08" rpy="0.1 {0.05 * i} 0"/><axis xyz="{AXES[i]}"/>'
            '<limit lower="-3" upper="3" effort="1" velocity="1"/></joint>'
        )
    joints.append(
        '<joint name="f" type="fixed"><parent link="l6"/><child link="flange"/><origin xyz="0 0 -0.05"/></joint>'
    )
    joints.append(
        '<joint name="t" type="fixed"><parent link="flange"/><child link="tip"/><origin xyz="0 0 -0.1"/></joint>'
    )
    text = "<robot name='r'>" + "".join(f"<link name='{n}'/>" for n in ["base", *links]) + "".join(joints)
    text += (
        '<joint name="b" type="fixed"><parent link="base"/><child link="torso"/><origin xyz="0 0 1"/></joint></robot>'
    )
    path = tmp_path / "r.urdf"
    path.write_text(text)
    return path


def test_chain_jacobian_matches_finite_differences(tmp_path):
    names = [f"j{i}" for i in (3, 1, 0, 2, 4, 6, 5)]  # columns in another order than the chain
    chain = command_ik.Chain(urdf(tmp_path), "flange", names)
    assert chain.base == "torso"
    q = np.random.default_rng(1).uniform(-1, 1, 7)
    t, jac = chain.jacobian(q)
    eps = 1e-6
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = eps
        t2, _ = chain.fk(q + dq)
        assert np.allclose((t2[:3, 3] - t[:3, 3]) / eps, jac[:3, i], atol=1e-5)
        drot = t2[:3, :3] @ t[:3, :3].T
        w = np.array([drot[2, 1] - drot[1, 2], drot[0, 2] - drot[2, 0], drot[1, 0] - drot[0, 1]]) / (2 * eps)
        assert np.allclose(w, jac[3:, i], atol=1e-5)


def test_chain_rejects_a_wrong_joint_set(tmp_path):
    with pytest.raises(ValueError):
        command_ik.Chain(urdf(tmp_path), "flange", [f"j{i}" for i in range(6)] + ["nope"])


def test_watch_records_commands_only_when_on():
    class S:
        cmd = {"left_arm_joint_state": np.zeros(7)}

        def observe(self, a):
            self.cmd = {k: np.asarray(v) for k, v in a.items() if k in self.cmd}

    def gen():
        yield {"left_arm_joint_state": [0.5] * 7, "x": 1}
        return "r"

    command_ik.STATE = None
    assert list(command_ik.watch(gen())) == [{"left_arm_joint_state": [0.5] * 7, "x": 1}]
    command_ik.STATE = S()
    out = list(command_ik.watch(gen()))
    assert out[0]["x"] == 1 and np.allclose(command_ik.STATE.cmd["left_arm_joint_state"], 0.5)
    command_ik.STATE = None
