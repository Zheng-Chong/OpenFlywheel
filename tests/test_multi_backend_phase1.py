"""CPU unit tests for Multi-Backend Phase 1 (env/assets, layout decoupling, dexhand RobotSpec)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.assets import (  # noqa: E402
    CONTAINER_MIN_MASS,
    AssetResolver,
    compile_asset_for_backend,
    load_asset_manifest,
    logical_object_id,
)
from env.assets.compiler import _effective_mass_kg, _write_asset_urdf  # noqa: E402
from env.backends import contracts  # noqa: E402
from env.robot_manager.robot_config import dexhand_spec, specs  # noqa: E402


def test_asset_manifest_and_resolver_multi_format(tmp_path):
    obj_dir = tmp_path / "Assets" / "Object" / "Real2Sim" / "Rigid" / "cup" / "00001"
    obj_dir.mkdir(parents=True)
    (obj_dir / "object.usdz").write_bytes(b"PK-fake-usdz")
    (obj_dir / "object.urdf").write_text("<robot name='cup'/>", encoding="utf-8")
    (obj_dir / "object.glb").write_bytes(b"glTF-fake")
    (obj_dir / "metadata.json").write_text(
        json.dumps({"physics": {"mass": 0.05, "cavity": {"radius": 0.04}}, "link_transforms": {"cup": [1, 0, 0, 0]}}),
        encoding="utf-8",
    )

    assert logical_object_id("Rigid", "cup", 1) == "Rigid/cup/00001"
    assert logical_object_id("Rigid", "cup", 1, library="Real2Sim") == "Real2Sim/Rigid/cup/00001"

    manifest = load_asset_manifest(obj_dir)
    assert manifest.asset_id == "Rigid/cup/00001"
    assert set(manifest.available_formats()) == {"usd", "urdf", "glb"}
    assert _effective_mass_kg(manifest) == CONTAINER_MIN_MASS

    isaac_res = AssetResolver("isaacsim").resolve_object(obj_dir)
    assert isinstance(AssetResolver("isaacsim"), contracts.AssetResolverProtocol)
    assert isaac_res.fmt == "usd" and isaac_res.path.endswith("object.usdz")

    mj_res = AssetResolver("mujoco").resolve_object(obj_dir)
    assert mj_res.fmt == "urdf" and mj_res.path.endswith("object.urdf")

    gen_res = AssetResolver("genesis").resolve_object(obj_dir)
    assert gen_res.fmt == "urdf" and gen_res.compiled is False


def test_asset_compiler_atomic_cache_and_mirror(tmp_path):
    obj_dir = tmp_path / "cup_usd_only"
    obj_dir.mkdir()
    (obj_dir / "object.usd").write_text("#usda 1.0\n", encoding="utf-8")
    (obj_dir / "metadata.json").write_text(json.dumps({"physics": {"mass": 0.03, "cavity": True}}), encoding="utf-8")

    calls = {"n": 0}

    def fake_exporter(src_usd: Path, out_dir: Path, manifest):
        calls["n"] += 1
        (out_dir / "visual.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        (out_dir / "collision.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        mass = _effective_mass_kg(manifest)
        urdf = _write_asset_urdf(out_dir, manifest.asset_id, "visual.obj", ["collision.obj"], mass)
        return urdf, {"entrypoint": urdf.name, "format": "urdf", "mass_kg": mass}

    cache_dir = tmp_path / "cache"
    mirror_dir = tmp_path / "mirror_empty"

    art1 = compile_asset_for_backend(
        obj_dir, "genesis", cache_dir=cache_dir, mirror_dir=mirror_dir, usd_exporter=fake_exporter
    )
    assert art1.reused_cache is False
    assert calls["n"] == 1
    assert f"{CONTAINER_MIN_MASS:.6f}" in Path(art1.path).read_text(encoding="utf-8")

    # Second call hits local cache without re-running exporter
    art2 = compile_asset_for_backend(
        obj_dir, "genesis", cache_dir=cache_dir, mirror_dir=mirror_dir, usd_exporter=fake_exporter
    )
    assert art2.reused_cache is True
    assert art2.cache_key == art1.cache_key
    assert calls["n"] == 1

    # AssetResolver auto-compiles when only USD is present for genesis
    resolver = AssetResolver("genesis", cache_dir=cache_dir, mirror_dir=mirror_dir, usd_exporter=fake_exporter)
    res = resolver.resolve_object(obj_dir)
    assert res.compiled is True and res.fmt == "urdf" and res.cache_key == art1.cache_key


def test_all_11_g1d_robot_specs_build_from_repo_contracts():
    all_names = specs.list_robot_specs()
    assert len(all_names) == 11
    for name in (
        "g1d",
        "g1d_mobile",
        "g1_d_calibrated",
        "g1d_sharpa_wave",
        "g1d_sharpa_wave_w01_se",
        "g1d_wuji_hand2_1",
        "g1d_wuji_hand2_1_with_glove",
        "g1d_wuji_hand2_2",
        "g1d_wuji_hand2_2_with_glove",
        "g1d_inspire_rh56dftp",
        "g1d_aurora_lite_ws",
    ):
        assert name in all_names

    # Check ActuatorGroup.as_kwargs() strips backend-neutral actuator_type
    sharpa = specs.get_robot_spec("g1d_sharpa_wave")
    assert Path(sharpa.urdf_path).is_file()
    assert "dexhand" in sharpa.actuators
    assert sharpa.actuators["dexhand"].actuator_type == "ideal_pd"
    assert "actuator_type" not in sharpa.actuators["dexhand"].as_kwargs()
    assert isinstance(sharpa.actuators["dexhand"].effort_limit_sim, dict)
    assert len(sharpa.actuators["dexhand"].joint_names_expr) == 44

    # Check Wuji gloved spec metadata
    wuji_g = specs.get_robot_spec("g1d_wuji_hand2_1_with_glove")
    assert wuji_g.extra_metadata["has_knit_glove"] is True
    assert len(wuji_g.actuators["dexhand"].joint_names_expr) == 40

    # Check Inspire RH56DFTP has exactly 12 passive mimic joints
    inspire = dexhand_spec.get_inspire_robot_spec()
    assert len(inspire.mimic_joints) == 12
    assert "inspire_active" in inspire.actuators and "inspire_passive" in inspire.actuators
    assert inspire.actuators["inspire_passive"].stiffness == 0.0

    # Check Aurora Lite WS
    aurora = dexhand_spec.get_aurora_robot_spec()
    assert Path(aurora.urdf_path).is_file()
    assert aurora.actuators["gripper"].joint_names_expr == [".*_aurora_.*_jaw_joint"]
    assert len(aurora.filtered_pairs) > 0

    with pytest.raises(NotImplementedError):
        specs.get_robot_spec("unknown_robot")
