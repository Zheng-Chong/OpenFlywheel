"""CPU unit tests for Multi-Backend Phase 0 (registry, capabilities, annotate fallback)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import sim_backend  # noqa: E402
from env.backends import contracts  # noqa: E402


def test_sim_backend_registry_and_precedence(monkeypatch):
    monkeypatch.delenv(sim_backend.OFW_ENV_VAR, raising=False)
    monkeypatch.delenv(sim_backend.ENV_VAR, raising=False)
    monkeypatch.delenv(sim_backend.SOLVER_ENV_VAR, raising=False)
    monkeypatch.delenv(sim_backend.LEGACY_NEWTON_SOLVER_ENV_VAR, raising=False)

    assert sim_backend.GENESIS in sim_backend.BACKENDS
    assert sim_backend.current() == sim_backend.ISAACSIM
    assert sim_backend.uses_kit(sim_backend.ISAACSIM) is True
    assert sim_backend.uses_kit(sim_backend.ISAACLAB_NEWTON) is True
    assert sim_backend.uses_kit(sim_backend.MUJOCO) is False
    assert sim_backend.uses_kit(sim_backend.GENESIS) is False

    # OFW_SIM_BACKEND takes precedence over legacy ROBODOJO_SIM_BACKEND
    monkeypatch.setenv(sim_backend.ENV_VAR, "mujoco")
    monkeypatch.setenv(sim_backend.OFW_ENV_VAR, "genesis")
    assert sim_backend.current() == "genesis"

    # select() keeps both env vars synchronized
    chosen = sim_backend.select("genesis")
    assert chosen == "genesis"
    assert sim_backend.current_solver() == "genesis_rigid"
    assert sim_backend.meta("genesis").topology_mode == "static_pool"
    assert sim_backend.meta("genesis").default_sif == "/shared/images/common/ofw-genesis-v1.sif"
    assert sim_backend.meta("genesis").max_workers_per_gpu == 8

    # Newton legacy solver env var respected
    monkeypatch.setenv(sim_backend.LEGACY_NEWTON_SOLVER_ENV_VAR, "steel")
    assert sim_backend.current_solver("isaaclab_newton") == "steel"

    # Capability gates
    assert sim_backend.supports("batch_gpu", "genesis") is True
    assert sim_backend.supports("fluid", "genesis") is False
    sim_backend.require_capabilities(["rigid", "articulation"], "genesis")
    with pytest.raises(NotImplementedError, match="fluid"):
        sim_backend.require_capabilities(["rigid", "fluid"], "genesis")
    assert contracts.check_backend_capabilities("mujoco", ["rigid", "batch_gpu"]) == ["batch_gpu"]


def test_annotate_stage_triangles_non_kit_fallback(monkeypatch):
    from scripts.datagen import annotate

    monkeypatch.setenv(sim_backend.OFW_ENV_VAR, "genesis")
    monkeypatch.setenv(sim_backend.ENV_VAR, "genesis")

    tris_world = np.array([[[1.0, 2.0, 3.0], [1.1, 2.0, 3.0], [1.0, 2.1, 3.0]]], dtype=float)
    obj = SimpleNamespace(prim_path="/World/envs/env_0/Rigid/cup/cup_0_1", sample_mesh_triangles=lambda: tris_world)
    rec = {"label": "target", "prim_path": obj.prim_path}
    lm = SimpleNamespace(object_records_by_type={"Rigid": SimpleNamespace(layout_records_by_env=[[rec]])})
    scene_mgr = SimpleNamespace(
        layout_manager=lm,
        env_origins=np.array([[1.0, 2.0, 0.0]]),
        _rigid_and_dynamic_objects=[{"cup_0_1": obj}],
        _articulation_objects=[{}],
        _geometry_objects=[{}],
        get_objects=lambda: {},
    )
    env = SimpleNamespace(scene_manager=scene_mgr)
    out = annotate.stage_triangles(env, "target")
    assert out.shape == (1, 3, 3)
    np.testing.assert_allclose(out[0, 0], [0.0, 0.0, 3.0])
