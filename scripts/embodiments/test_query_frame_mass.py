"""Query-frame mass fallback for dexhand revisions whose vendor_dynamics omit mass.

Isaac's URDF importer assigns 1 kg to links with no `<inertial><mass>`. Frozen
embodiment revisions store empty `rigid_bodies` entries, so those frames must
receive the same 1e-7 kg placeholder the in-repo vendor files already author.
Links that carry a real mass are left alone. pxr is optional in CI.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env.robot_manager.robot_config._g1d_common import (  # noqa: E402
    QUERY_FRAME_PLACEHOLDER_INERTIA,
    QUERY_FRAME_PLACEHOLDER_MASS_KG,
    QUERY_FRAME_SUFFIXES,
    apply_query_frame_masses,
    link_inertial_mass,
    query_frame_mass_overrides,
)

ROBOTS = ROOT / "real2sim" / "robot"
GLOVE = "g1d_wuji_hand2_1_with_glove"
GLOVE_QUERY_FRAMES = {
    f"{side}_{name}"
    for side in ("l", "r")
    for name in (
        "thumb_tip",
        "index_finger_tip",
        "middle_finger_tip",
        "ring_finger_tip",
        "pinky_tip",
        "wrist_imu_frame",
    )
}


def _urdf(model: str) -> ET.Element:
    return ET.parse(ROBOTS / model / "robot.urdf").getroot()


def _dynamics(model: str) -> dict:
    path = ROBOTS / model / "vendor_dynamics.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _blank_dynamics(urdf: ET.Element) -> dict:
    """Assembler shape: every hand link is present and its rigid-body attrs are empty."""
    names = [link.get("name") for link in urdf.findall("link")]
    bodies = {name: {} for name in names}
    return {"left": {"rigid_bodies": bodies}, "right": {"rigid_bodies": bodies}}


def _vendor_pair(dynamics: dict, name: str) -> tuple[float, tuple[float, float, float]] | None:
    for data in dynamics.values():
        attrs = (data.get("rigid_bodies") or {}).get(name) or {}
        if "physics:mass" in attrs and "physics:diagonalInertia" in attrs:
            raw = attrs["physics:diagonalInertia"]
            parsed = json.loads(raw.replace("(", "[").replace(")", "]")) if isinstance(raw, str) else raw
            return float(attrs["physics:mass"]), (float(parsed[0]), float(parsed[1]), float(parsed[2]))
    return None


def _assert_pair(actual: tuple[float, tuple[float, float, float]], expected: tuple[float, tuple[float, float, float]]):
    assert actual[0] == pytest.approx(expected[0])
    assert actual[1] == pytest.approx(expected[1])


def test_blank_vendor_dynamics_placeholder_is_only_the_massless_query_frames():
    urdf = _urdf(GLOVE)
    overrides = query_frame_mass_overrides(urdf.findall("link"), _blank_dynamics(urdf))
    assert set(overrides) == GLOVE_QUERY_FRAMES
    for name, (mass, inertia) in overrides.items():
        assert mass == pytest.approx(QUERY_FRAME_PLACEHOLDER_MASS_KG)
        assert inertia == pytest.approx(QUERY_FRAME_PLACEHOLDER_INERTIA)
        assert name.endswith(QUERY_FRAME_SUFFIXES)
        assert link_inertial_mass(next(link for link in urdf.findall("link") if link.get("name") == name)) is None
    distal = next(link for link in urdf.findall("link") if link.get("name") == "l_index_finger_distal")
    assert link_inertial_mass(distal) == pytest.approx(0.0078, rel=0.05)
    assert "l_index_finger_distal" not in overrides


def test_repo_vendor_dynamics_keep_authored_query_masses_and_skip_real_links():
    urdf = _urdf(GLOVE)
    dynamics = _dynamics(GLOVE)
    overrides = query_frame_mass_overrides(urdf.findall("link"), dynamics)
    assert set(overrides) == GLOVE_QUERY_FRAMES
    for name in GLOVE_QUERY_FRAMES:
        _assert_pair(overrides[name], _vendor_pair(dynamics, name))
    assert "l_index_finger_distal" not in overrides
    assert "l_thumb_middle_cover" not in overrides


def test_authored_urdf_mass_is_not_replaced_when_vendor_omits_it():
    urdf = _urdf("g1d_sharpa_wave")
    blank = query_frame_mass_overrides(urdf.findall("link"), _blank_dynamics(urdf))
    assert blank == {}
    fingertip = next(link for link in urdf.findall("link") if link.get("name") == "left_index_fingertip")
    assert link_inertial_mass(fingertip) == pytest.approx(1e-6)

    dynamics = _dynamics("g1d_sharpa_wave")
    overrides = query_frame_mass_overrides(urdf.findall("link"), dynamics)
    assert "left_index_fingertip" in overrides
    _assert_pair(overrides["left_index_fingertip"], _vendor_pair(dynamics, "left_index_fingertip"))
    assert "left_index_elastomer" not in overrides
    assert "left_index_DP" not in overrides


def test_tip_sensor_frames_keep_their_real_mass():
    urdf = _urdf("g1d_wuji_hand2_2")
    dynamics = _dynamics("g1d_wuji_hand2_2")
    overrides = query_frame_mass_overrides(urdf.findall("link"), dynamics)
    assert "l_index_finger_tip" in overrides
    assert "l_index_finger_tip_sensor_frame" not in overrides
    sensor = next(link for link in urdf.findall("link") if link.get("name") == "l_index_finger_tip_sensor_frame")
    assert link_inertial_mass(sensor) == pytest.approx(0.0029)

    blank = query_frame_mass_overrides(urdf.findall("link"), _blank_dynamics(urdf))
    assert "l_index_finger_tip_sensor_frame" not in blank
    assert "l_index_finger_tip" in blank


def test_non_query_massless_link_and_zero_mass_query_frame():
    urdf = ET.fromstring(
        """
        <robot name="toy">
          <link name="d435_link"/>
          <link name="l_index_finger_tip"><inertial><mass value="0"/></inertial></link>
          <link name="l_thumb_tip"><inertial><mass value="0.004"/></inertial></link>
          <link name="r_wrist_imu_frame"/>
        </robot>
        """
    )
    overrides = query_frame_mass_overrides(urdf.findall("link"), {"left": {"rigid_bodies": {}}})
    assert set(overrides) == {"l_index_finger_tip", "r_wrist_imu_frame"}
    assert "d435_link" not in overrides
    assert "l_thumb_tip" not in overrides


def test_apply_overwrites_importer_default_and_leaves_real_mass():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    urdf = _urdf(GLOVE)
    overrides = query_frame_mass_overrides(urdf.findall("link"), _blank_dynamics(urdf))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Robot")
    robot = stage.GetPrimAtPath("/Robot")
    for name in overrides:
        prim = UsdGeom.Xform.Define(stage, f"/Robot/{name}").GetPrim()
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(1.0)
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    distal = UsdGeom.Xform.Define(stage, "/Robot/l_index_finger_distal").GetPrim()
    distal_api = UsdPhysics.MassAPI.Apply(distal)
    distal_api.CreateMassAttr(0.0078)
    distal_api.CreateDiagonalInertiaAttr(Gf.Vec3f(5e-7, 5e-7, 2e-7))

    apply_query_frame_masses(robot, overrides)

    tip = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Robot/l_index_finger_tip"))
    assert tip.GetMassAttr().Get() == pytest.approx(QUERY_FRAME_PLACEHOLDER_MASS_KG)
    diag = tip.GetDiagonalInertiaAttr().Get()
    assert [float(diag[i]) for i in range(3)] == pytest.approx(list(QUERY_FRAME_PLACEHOLDER_INERTIA))
    assert UsdPhysics.MassAPI(distal).GetMassAttr().Get() == pytest.approx(0.0078)
    untouched = [float(UsdPhysics.MassAPI(distal).GetDiagonalInertiaAttr().Get()[i]) for i in range(3)]
    assert untouched == pytest.approx([5e-7, 5e-7, 2e-7])


def test_apply_raises_when_the_query_frame_prim_is_missing():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Robot")
    with pytest.raises(ValueError, match="Missing query frame: l_index_finger_tip"):
        apply_query_frame_masses(
            stage.GetPrimAtPath("/Robot"),
            {"l_index_finger_tip": (QUERY_FRAME_PLACEHOLDER_MASS_KG, QUERY_FRAME_PLACEHOLDER_INERTIA)},
        )
