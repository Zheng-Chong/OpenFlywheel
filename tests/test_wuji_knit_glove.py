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


def test_knit_glove_is_fixed_on_and_required_for_glove_embodiments(tmp_path, monkeypatch):
    import pytest

    mod = _import_glove_module()
    monkeypatch.setattr(mod, "_install_hooks", lambda: None)
    monkeypatch.setattr(mod, "_PENDING_SPECS", {})

    prim = types.SimpleNamespace(GetPath=lambda: "/World/envs/env_0/robot0")

    # Even if a legacy env var tries to disable the glove, it is ignored (fixed appearance).
    monkeypatch.setenv("OFW_WUJI_KNIT_GLOVE", "0")
    skin = tmp_path / "glove_skin.npz"
    skin.write_bytes(b"PK\x03\x04dummy-npz")
    assert mod.attach_wuji_knit_glove(prim, tmp_path, required=True) is True
    assert "/World/envs/env_0/robot0" in mod._PENDING_SPECS

    # Missing glove_skin.npz raises when required=True, and returns False for non-glove models.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert mod.attach_wuji_knit_glove(prim, empty_dir, required=False) is False
    with pytest.raises(FileNotFoundError):
        mod.attach_wuji_knit_glove(prim, empty_dir, required=True)

    # Unpulled Git LFS pointer raises loudly instead of silently skipping.
    lfs_dir = tmp_path / "lfs"
    lfs_dir.mkdir()
    (lfs_dir / "glove_skin.npz").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Git LFS"):
        mod.attach_wuji_knit_glove(prim, lfs_dir, required=True)
