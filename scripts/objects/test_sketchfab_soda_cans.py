"""CPU unit tests for scripts/objects/sketchfab_soda_cans.py (no pxr/Isaac dependency)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import object_names  # noqa: E402
import sketchfab_soda_cans as ssc  # noqa: E402


def test_can_specs_and_object_names_alignment():
    assert [c.index for c in ssc.CAN_SPECS] == [14, 15, 16, 17, 18, 19]
    assert len({c.node_name for c in ssc.CAN_SPECS}) == 6
    assert len({c.material_name for c in ssc.CAN_SPECS}) == 6

    table = object_names.load()
    for spec in ssc.CAN_SPECS:
        oid = f"Rigid/soda_can/{spec.index:05d}"
        assert oid in table, f"Missing {oid} in object_names.json"
        assert table[oid]["category"] == {"en": "can", "zh": "罐子"}
        assert tuple(table[oid]["en"]) == spec.names_en
        assert tuple(table[oid]["zh"]) == spec.names_zh
    assert object_names.problems(table) == []


def test_collider_flat_bottom_and_physx_limits():
    lo = np.array([-0.029, -0.029, -0.0778])
    hi = np.array([0.029, 0.029, 0.0778])
    pts, faces = ssc.build_can_collider(lo, hi)

    assert len(pts) == 64
    assert len(pts) <= 64
    assert ssc.signed_volume(pts, faces) > 0.0

    # Bottom vertices must sit strictly on z_min with >= 1.5 mm gap to the next ring (PhysX plane merge tolerance).
    z_vals = np.unique(np.round(pts[:, 2], 6))
    assert len(z_vals) == 4
    assert np.isclose(z_vals[0], lo[2], atol=1e-6)
    assert z_vals[1] - z_vals[0] >= 0.0015
    assert np.isclose(z_vals[-1], hi[2], atol=1e-6)


def test_metadata_and_description_schema():
    spec = ssc.CAN_SPECS[2]  # Sprite
    lo = np.array([-0.029, -0.029, -0.0778])
    hi = np.array([0.029, 0.029, 0.0778])
    pts, faces = ssc.build_can_collider(lo, hi)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/soda_can/{spec.index}"))

    meta = ssc.build_metadata(spec, uid, pts, faces)
    assert meta["uuid"] == uid
    assert meta["physics"]["mass"] == ssc.SEALED_CAN_MASS_KG
    assert meta["physics"]["mass"] <= 0.5
    assert "friction" not in meta["physics"]
    assert meta["provenance"]["license"] == "CC-BY-NC-4.0"
    assert meta["provenance"]["commercial"] is False
    assert meta["runtime_ready"] is False

    desc = ssc.build_description(spec, uid, hi - lo)
    assert desc["uuid"] == uid
    assert len(desc["description"]) == 5
    assert desc["names"]["en"] == list(spec.names_en)
    assert desc["names"]["zh"] == list(spec.names_zh)


def test_ready_stamping(tmp_path):
    rigid_dir = tmp_path / "Rigid"
    check_dir = tmp_path / "check"
    lo = np.array([-0.029, -0.029, -0.0778])
    hi = np.array([0.029, 0.029, 0.0778])
    pts, faces = ssc.build_can_collider(lo, hi)

    for spec in ssc.CAN_SPECS:
        idx = f"{spec.index:05d}"
        obj_dir = rigid_dir / "soda_can" / idx
        obj_dir.mkdir(parents=True)
        uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/soda_can/{spec.index}"))
        (obj_dir / "metadata.json").write_text(json.dumps(ssc.build_metadata(spec, uid, pts, faces)), encoding="utf-8")
        cdir = check_dir / "Rigid" / "soda_can" / idx / "preview"
        cdir.mkdir(parents=True)
        (cdir / "check.json").write_text(
            json.dumps(
                {
                    "settle": "pass",
                    "z_m": 0.0778,
                    "expect_z_m": 0.0778,
                    "tilt_deg": 0.0,
                    "speed_m_s": 0.0012,
                    "checked_at": "2026-12-08 22:17:52",
                }
            ),
            encoding="utf-8",
        )

    rc = ssc.main(["ready", "--out", str(rigid_dir), "--check-dir", str(check_dir)])
    assert rc == 0
    for spec in ssc.CAN_SPECS:
        meta = json.loads((rigid_dir / "soda_can" / f"{spec.index:05d}" / "metadata.json").read_text(encoding="utf-8"))
        assert meta["runtime_ready"] is True
        assert meta["validation"]["settle"] == "pass"
        assert meta["validation"]["z_err_m"] == 0.0
