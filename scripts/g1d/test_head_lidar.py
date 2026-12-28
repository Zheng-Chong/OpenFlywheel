"""The head lidar without the simulator (env/lidar_manager); with it: scripts/g1d/check_head_lidar.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from env.lidar_manager.lidar_manager import make_lidar_manager  # noqa: E402

ROBOT = {"robot_name": "g1d_wuji_hand2_1_with_glove", "lidar": "mid360"}


def test_only_when_the_robot_yml_has_one():
    for path in (ROOT / "env_cfg/robot").glob("*.yml"):
        assert make_lidar_manager(yaml.safe_load(path.read_text()), 1) is None, path.name
    for robot, num_envs in ((ROBOT | {"lidar": "avia"}, 1), (ROBOT | {"robot_name": "x5"}, 1), (ROBOT, 2)):
        with pytest.raises(ValueError, match="no lidar for"):
            make_lidar_manager({"robots": [robot]}, num_envs)


def test_scan_is_as_livox_driver_gives_it():
    lidar = make_lidar_manager({"robots": [ROBOT]}, 1)
    assert len(lidar.azimuth) == len(lidar.elevation) == 800_000
    n = 20_000
    table = {"x": np.full(n, 90.0), "y": np.zeros(n), "z": np.arange(n) % 2 * 2.0, "scalar": np.full(n, 0.5)}
    pose = SimpleNamespace(posM=[1.0, 2.0, 3.0], orientation=[0.1, 0.2, 0.3, 0.9])
    lidar._output = lambda: SimpleNamespace(numElements=n, frameEnd=pose, **table)
    lidar.sim, lidar.rng = SimpleNamespace(current_time=0.1), np.random.default_rng(0)
    scan = lidar._scan(19_998, 4_000)
    assert scan["offset_time"][:4].tolist() == [99_990_000, 99_995_000, 0, 5_000]
    assert scan["line"][:4].tolist() == [2, 3, 0, 1]
    assert scan["reflectivity"][0] == 127 and scan["quat"].tolist() == [0.9, 0.1, 0.2, 0.3]
    assert not scan["xyz"][::2].any()  # no return
    np.testing.assert_allclose(scan["xyz"][1::2].mean(axis=0), [0.0, 2.0, 0.0], atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(scan["xyz"][1::2], axis=1).std(), 0.02, rtol=0.1)
