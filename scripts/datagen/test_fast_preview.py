import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.modules.setdefault("env.seeding", ModuleType("env.seeding"))
sys.modules["env.seeding"].seed_everywhere = getattr(sys.modules["env.seeding"], "seed_everywhere", lambda *a: None)

from scripts.datagen import collect, run_batch  # noqa: E402

ENV_CFG = ROOT / "env_cfg"
FAST_CFGS = sorted(ENV_CFG.glob("*wuji*_x_anything_wb_fast.yml"))


def test_wuji_fast_preview_cfgs_exist():
    fast_cams = sorted((ENV_CFG / "camera").glob("*_fast.yml"))
    assert len(fast_cams) >= 2


@pytest.mark.parametrize("fast_path", FAST_CFGS, ids=lambda p: p.stem)
def test_fast_preview_only_changes_rendering(fast_path):
    fast = yaml.safe_load(fast_path.read_text())
    full = yaml.safe_load((ENV_CFG / fast_path.name.replace("_fast.yml", ".yml")).read_text())
    assert fast["config_name"] == full["config_name"]  # same layout directory
    assert fast["config"]["sim"] == full["config"]["sim"]  # same physics
    assert fast["config"]["robot"] == full["config"]["robot"]
    assert fast["config"]["camera"] == full["config"]["camera"] + "_fast"
    assert (ENV_CFG / "camera" / f"{fast['config']['camera']}.yml").exists()
    assert fast["observation"]["vision"]["cameras"] == ["cam_head"]
    assert fast["observation"]["vision"]["depth"] is False
    assert fast["observation"]["robot"] == full["observation"]["robot"]
    assert fast["observation"]["collect_freq"] == full["observation"]["collect_freq"]


def _collect_cfg(tmp_path, *extra):
    argv = ["collect.py", "--task", "t", "--env-cfg", "g1d", "--seed", "9", "--output", str(tmp_path / "out")]
    with (
        patch.object(sys, "argv", [*argv, "--layout-ids", "0", *extra]),
        patch.object(collect.experts, "record", lambda *a: None),
        patch.object(collect, "layout_files", lambda *a: [Path("t_0.json")]),
        patch("scripts.g1d.scripted_demo.main") as run,
        patch.dict(os.environ, {}, clear=False),
        patch.object(collect.importlib, "import_module", lambda name: SimpleNamespace(__name__=name)),
    ):
        collect.main()
        run.assert_called_once()
        return json.loads(os.environ[collect.ENV_KEY])


def test_collect_no_render_needs_no_trajectory(tmp_path):
    with pytest.raises(SystemExit):
        _collect_cfg(tmp_path, "--no-render")
    assert _collect_cfg(tmp_path, "--no-trajectory", "--no-render")["render"] is False
    assert _collect_cfg(tmp_path / "b", "--no-trajectory")["render"] is True


def test_run_batch_no_render_needs_no_trajectory(tmp_path):
    out = tmp_path / "batch"
    argv = ["run_batch.py", "--output", str(out), "--task", "t", "--env-cfg", "g1d", "--no-render"]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit):
        run_batch.main()
    assert not out.exists()


class _Env:
    """Records which observation reader record_episode uses; the plugin rejects right after the first read."""

    num_envs, task_name, config_name, dt, eval_seed = 1, "t", "g1d", 1 / 300, 9
    current_env_seed_map = [0]

    def __init__(self, layout):
        self.calls = []
        self.success, self.end_flag = [True], [False]
        self.seed_manager = SimpleNamespace(
            seed_info={0: {"scene_layout": str(layout)}}, get_seed_scene_info=lambda layout_id: {}
        )

    def get_obs(self):
        self.calls.append("full")
        return {"instruction": "pick", "vision": {}, "state": {}}

    def get_obs_state_only(self):
        self.calls.append("state")
        return {"instruction": "pick", "vision": {}, "state": {}}


@pytest.mark.parametrize("render, expected", [(True, "full"), (False, "state")])
def test_record_episode_reads_state_only_without_render(tmp_path, render, expected):
    layout = tmp_path / "t_0.json"
    layout.write_text("{}")
    env = _Env(layout)
    episode = SimpleNamespace(reject="no grasp", summary=lambda: {})
    plugin = SimpleNamespace(TASK="t", ACCEPTANCE=1, HOLD=5, STEP_LIM=100, Episode=lambda e: episode, __name__="p")
    cfg = dict(trajectory=False, render=render, env_cfg="g1d", fps=30)
    with (
        patch.object(collect, "robot_model", lambda e: None),
        patch.object(collect, "mobile_base_states_enabled", lambda e: False),
        patch.object(collect, "planned_poses", lambda info: {}),
    ):
        collect.record_episode(env, plugin, tmp_path, cfg)
    assert env.calls == [expected]
    assert json.loads((tmp_path / "episode_000000.json").read_text())["reason"] == "no grasp"
