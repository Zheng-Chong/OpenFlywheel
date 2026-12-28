"""Exercise the actual collector + seed manager + filesystem, with deterministic publication barriers."""

import ast
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import h5py
import pytest

from scripts.datagen import collect
from scripts.datagen.layout_pool import ClaimingSeedManager, LayoutPool
from scripts.datagen.test_datagen import FakeEnv, Plugin


def test_collector_exception_drains_before_kit_can_replace_exit_status(tmp_path):
    # Kit is not importable on CPU. Execute the real entry point around a failing
    # main and an atexit callback exhibiting the observed successful Kit exit.
    main = Path(collect.ROOT) / "src/eval_client/main.py"
    entry = main.read_text().split('if __name__ == "__main__":')[-1]
    script = (
        """import os, sys, atexit, types
atexit.register(lambda: os._exit(0))
def _is_datagen_worker(): return True
def main(): raise OSError("disk full")
def close(): open(sys.argv[1],"w").close()
sys.modules["scripts.datagen.collect"] = types.SimpleNamespace(close_episode_writes=close)
if __name__ == "__main__":"""
        + entry
    )
    drained = tmp_path / "drained"
    p = subprocess.run(
        [sys.executable, "-c", script, str(drained)], env=dict(os.environ, OFW_DATAGEN="{}"), capture_output=True
    )
    assert p.returncode == 1 and b"disk full" in p.stderr and drained.exists()


def _manager(root, env):
    pool = LayoutPool(root / "pool", root)
    return ClaimingSeedManager(env.seed_manager, pool)


def _worker(root, mode, ready, proceed):
    env = FakeEnv(root / "layout.json")
    env.seed_manager = sm = _manager(root, env)
    assert sm.get_seeds() == [3]
    plugin = Plugin()
    if mode == "reject":
        plugin.HOLD = 99
    encoder = ModuleType("XPolicyLab.utils.process_data")
    encoder.encode_image_bit = lambda _: b"\xff\xd8\xff\xe0frames\xff\xd9"
    cfg = dict(env_cfg="cfg", fps=30, output=str(root), plugin=plugin.__name__)
    publish = collect._write_sidecar_atomic

    publishing = threading.Event()

    def blocked(side, quality):
        publishing.set()
        assert proceed.poll(30) and proceed.recv()
        if mode == "fail":
            raise OSError("disk full")
        publish(side, quality)

    with (
        patch.dict(sys.modules, {plugin.__name__: plugin, "XPolicyLab.utils.process_data": encoder}),
        patch.dict(os.environ, {collect.ENV_KEY: json.dumps(cfg), "OFW_ASYNC_WRITE": "1"}),
        patch.object(collect, "_write_sidecar_atomic", blocked),
    ):
        collect.eval_one_episode(env, None)
        sm.eval_step()
        # A later PhysX exception must not mark the already submitted layout broken.
        sm.mark_broken([3])
        assert sm.get_seeds() == [4]  # next simulation can start before publication
        assert publishing.wait(10)
        ready.set()
        try:
            env.finish_episode_writes()
        finally:
            sm.release_current()


@pytest.mark.parametrize("mode", ["accept", "reject", "fail", "term", "kill"])
def test_slow_writer_and_second_process(tmp_path, mode):
    (tmp_path / "layout.json").write_text("{}")
    env = FakeEnv(tmp_path / "layout.json")
    sm = _manager(tmp_path, env)
    sm.pool.ensure_initialized([3, 4])
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    proceed, advance = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_worker, args=(tmp_path, mode, ready, proceed))
    worker.start()
    try:
        assert ready.wait(30)
        assert sm.get_seeds() is None
        assert not (tmp_path / "episode_000003.json").exists()
        if mode in {"term", "kill"}:
            os.kill(worker.pid, signal.SIGTERM if mode == "term" else signal.SIGKILL)
        else:
            advance.send(True)
        worker.join(timeout=30)
        assert worker.exitcode is not None
        if mode in {"accept", "reject"}:
            assert worker.exitcode == 0
            q = json.loads((tmp_path / "episode_000003.json").read_text())
            assert q["accepted"] is (mode == "accept")
            if q["accepted"]:
                with h5py.File(tmp_path / "episode_000003.hdf5") as h:
                    assert len(h["state/left_arm_joint_states"]) == q["frames"] == 4
            else:
                assert (tmp_path / "episode_000003.npz").is_file()
            assert sm.get_seeds() == [4]
        else:
            assert worker.exitcode != 0
            assert sm.get_seeds() == [3]  # publish failed/interrupted, no broken-tries penalty
            assert not sm.pool.snapshot()["broken"]
            env.seed_manager = sm
            plugin = Plugin()
            plugin.Episode = lambda _: SimpleNamespace(reject="bad layout", summary=lambda: {})
            collect.record_episode(env, plugin, tmp_path, dict(env_cfg="cfg", fps=30))
            sm.eval_step()
            assert json.loads((tmp_path / "episode_000003.json").read_text())["reason"] == "bad layout"
            assert not (tmp_path / "episode_000003.hdf5").exists()  # stale accepted payload
            assert sm.get_seeds() == [4]
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
        advance.close()
        proceed.close()


@pytest.mark.parametrize("failure,rc", [("foreground", 1), ("late_write", 1), ("none", 0)])
def test_real_worker_exit_status_survives_kit_shutdown(failure, rc):
    # Execute the real exit path in a subprocess. Kit's fast app.close/atexit
    # can terminate the interpreter successfully without returning to Python.
    p = Path(__file__).resolve().parents[2] / "src/eval_client/main.py"
    tree = ast.parse(p.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    offset = next(i for i, n in enumerate(main.body) if ast.unparse(n) == "_finish_worker_output(env)")
    main.body = main.body[offset:]
    setup = f"""
import os, sys, atexit
from types import SimpleNamespace
atexit.register(os._exit, 0)
env = SimpleNamespace(close=lambda:None)
simulation_app = SimpleNamespace(close=lambda:os._exit(0))
strict_datagen = True
unhandled_errors = {int(failure == "foreground")}
_delete_resume_manifest = _close_model_client = lambda env: None
def _finish_worker_output(env):
    if {failure == "late_write"}: raise OSError("disk full")
"""
    hook = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_is_datagen_worker")
    source = setup + "\n" + "\n".join(map(ast.unparse, [hook, main, tree.body[-1]]))
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, env=dict(os.environ, OFW_DATAGEN="{}"))
    assert result.returncode == rc, result.stderr
