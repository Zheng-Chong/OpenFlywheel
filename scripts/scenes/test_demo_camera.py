"""CPU tests of the episode demo cameras (src/eval_client/demo_camera.py) and scene views.json files."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval_client import demo_camera as dc  # noqa: E402


def test_views_files_are_valid(tmp_path, monkeypatch):
    scene_dir = tmp_path / "real_scene4_school"
    scene_dir.mkdir()
    sample = {
        "room": "real_scene4",
        "views": {
            "overview": {"eye": [1.5, -1.2, 1.6], "target": [0.0, 0.0, 0.8], "fov": 55},
            "side": {"eye": [0.0, -1.5, 1.2], "target": [0.0, 0.0, 0.85], "fov": 50},
        },
    }
    (scene_dir / "views.json").write_text(json.dumps(sample))
    monkeypatch.setattr(dc, "SCENES_DIR", tmp_path)

    views = dc.scene_views("real_scene4")
    assert {"overview", "side"} <= set(views)
    for name, view in views.items():
        eye, target = np.asarray(view["eye"], float), np.asarray(view["target"], float)
        assert eye.shape == target.shape == (3,), name
        assert np.linalg.norm(target - eye) > 0.2, name
        assert 10 < view["fov"] < 120, name
    assert dc.scene_views("no_such_room") == {}


def test_parse_specs():
    views = {
        "a": {"eye": [0, 0, 1], "target": [1, 0, 1], "fov": 60},
        "b": {"eye": [0, 0, 2], "target": [0, 1, 1], "fov": 50},
    }
    got = dc.parse_specs(["a,b", "eye=1,2,3;target=0,0,0;fov=45"], views)
    assert [n for n, _ in got] == ["a", "b", "view2"]
    assert got[2][1] == {"eye": [1.0, 2.0, 3.0], "target": [0.0, 0.0, 0.0], "fov": 45.0}
    with pytest.raises(ValueError, match="unknown camera view"):
        dc.parse_specs(["c"], views)
    with pytest.raises(ValueError, match="lacks target"):
        dc.parse_specs(["eye=1,2,3"], views)
    with pytest.raises(ValueError, match="repeat"):
        dc.parse_specs(["a", "a"], views)


def test_look_quat_points_camera_x_at_target():
    from scipy.spatial.transform import Rotation

    eye, target = np.array([1.0, -2.0, 1.5]), np.array([0.0, 0.0, 0.8])
    w, x, y, z = dc.look_quat(eye, target)
    rot = Rotation.from_quat([x, y, z, w])
    forward = rot.apply([1.0, 0.0, 0.0])
    assert np.allclose(forward, (target - eye) / np.linalg.norm(target - eye), atol=1e-6)
    assert abs(rot.apply([0.0, 1.0, 0.0])[2]) < 1e-6  # no roll: the camera's left stays level


def test_inset():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    small = np.full((480, 640, 3), 100, np.uint8)
    out = dc.inset(frame, small)
    sw = int(1920 * dc.PIP_WIDTH)
    sh = round(sw * 480 / 640)
    y1, x1 = 1080 - dc.PIP_MARGIN, 1920 - dc.PIP_MARGIN
    assert (out[y1 - sh : y1, x1 - sw : x1] == 100).all()
    assert (out[y1 - sh - 1, x1 - sw] == 255).all()
    assert (out[:100, :100] == 0).all() and frame.max() == 0
