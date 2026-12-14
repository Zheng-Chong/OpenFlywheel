"""CPU unit tests for Wuji knit glove regex/multi-env prim-path matching."""

from __future__ import annotations

import importlib
import sys
import types


def _import_glove_module():
    """Import `_wuji_knit_glove` in CPU environments without Isaac Sim `pxr`."""
    if "pxr" not in sys.modules:
        pxr_mod = types.ModuleType("pxr")
        for name in ("Gf", "Sdf", "Usd", "UsdGeom", "UsdShade", "Vt"):
            setattr(pxr_mod, name, types.SimpleNamespace())
        sys.modules["pxr"] = pxr_mod
    return importlib.import_module("env.robot_manager.robot_config._wuji_knit_glove")


def test_match_registered_paths_exact_and_regex():
    mod = _import_glove_module()

    art_exact = types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path="/World/Robot"))
    cands = {"/World/Robot": object(), "/World/Other": object()}
    assert mod._match_registered_paths(art_exact, cands) == [("/World/Robot", 0)]

    art_regex = types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path="/World/envs/env_.*/robot0"))
    cands_multi = {
        "/World/envs/env_0/robot0": object(),
        "/World/envs/env_2/robot0": object(),
        "/World/envs/env_0/robot1": object(),
    }
    assert mod._match_registered_paths(art_regex, cands_multi) == [
        ("/World/envs/env_0/robot0", 0),
        ("/World/envs/env_2/robot0", 2),
    ]


def test_match_registered_paths_via_root_physx_view():
    mod = _import_glove_module()

    art_view = types.SimpleNamespace(
        cfg=types.SimpleNamespace(prim_path="/World/envs/env_.*/robot0"),
        root_physx_view=types.SimpleNamespace(
            prim_paths=[
                "/World/envs/env_0/robot0/pelvis",
                "/World/envs/env_1/robot0/pelvis",
            ]
        ),
    )
    cands = {
        "/World/envs/env_0/robot0": object(),
        "/World/envs/env_1/robot0": object(),
    }
    assert mod._match_registered_paths(art_view, cands) == [
        ("/World/envs/env_0/robot0", 0),
        ("/World/envs/env_1/robot0", 1),
    ]
