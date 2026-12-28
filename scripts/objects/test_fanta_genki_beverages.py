"""CPU unit tests for Fanta (`soda_can/00020`), Genki Forest (`plastic_bottle_genki/00000`), and Green Nongfu Spring."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import make_fanta_can  # noqa: E402
import make_genki_bottle  # noqa: E402
import make_nongfu_green_bottle  # noqa: E402


def test_fanta_can_geometry_and_hulls():
    geo = make_fanta_can.build_geometry()
    parts = geo["parts"]
    assert list(parts.keys())[0] == "model"
    assert set(parts.keys()) >= {"model", "bottom", "top", "lid", "score", "tab"}
    for name, (pts, faces) in parts.items():
        assert make_fanta_can.signed_volume(pts, faces) > 0.0, name

    hulls = geo["hulls"]
    assert len(hulls) == 1
    hull = hulls[0]
    assert len(hull) <= 64
    zs = hull[:, 2]
    assert np.all((zs == 0.0) | (zs >= 0.0015))
    assert 345.0 < geo["brim_ml"] < 375.0

    # Check outer dimensions match 58.0 mm x 153.0 mm commercial 350 ml sleek can spec
    all_pts = np.concatenate([p for p, _ in parts.values()], axis=0)
    assert np.isclose(np.ptp(all_pts[:, 0]) * 1000.0, 58.0, atol=0.3)
    assert np.isclose(np.ptp(all_pts[:, 2]) * 1000.0, 153.0, atol=0.3)


def test_genki_bottle_geometry_and_hulls():
    geo = make_genki_bottle.build_geometry()
    parts = geo["parts"]
    assert list(parts.keys())[0] == "model"
    assert set(parts.keys()) == {"model", "water", "label_back", "label", "cap"}
    for name, (pts, faces) in parts.items():
        assert make_genki_bottle.signed_volume(pts, faces) > 0.0, name

    hulls = geo["hulls"]
    assert len(hulls) == 10
    for idx, hull in enumerate(hulls):
        assert len(hull) <= 64, f"hull_{idx} has {len(hull)} verts"
    bot_z = hulls[0][:, 2]
    assert np.all((bot_z == 0.0) | (bot_z >= 0.0015))

    # Check curvy hourglass dimensions (70.6 mm max belly, 54.0 mm waist, 214.0 mm total height) & ~480 ml water
    body_pts = parts["model"][0]
    all_pts = np.concatenate([p for p, _ in parts.values()], axis=0)
    assert np.isclose(np.ptp(body_pts[:, 0]) * 1000.0, 70.6, atol=0.4)
    assert np.isclose(np.ptp(all_pts[:, 2]) * 1000.0, 214.0, atol=0.4)
    assert make_genki_bottle.WAIST_D_MIN < make_genki_bottle.HIP_D_MAX < make_genki_bottle.BODY_D_MAX
    assert 455.0 < geo["water_ml"] < 505.0


def test_nongfu_green_bottle_geometry_and_hulls():
    geo = make_nongfu_green_bottle.build_geometry()
    parts = geo["parts"]
    assert list(parts.keys())[0] == "model"
    assert set(parts.keys()) == {"model", "water", "cap", "label", "label_back"}
    for name, (pts, faces) in parts.items():
        assert make_nongfu_green_bottle.signed_volume(pts, faces) > 0.0, name

    hulls = geo["hulls"]
    assert len(hulls) == 10
    for idx, hull in enumerate(hulls):
        assert len(hull) <= 64, f"hull_{idx} has {len(hull)} verts"
    bot_z = hulls[0][:, 2]
    assert np.all((bot_z == 0.0) | (bot_z >= 0.0015))

    body_pts = parts["model"][0]
    all_pts = np.concatenate([p for p, _ in parts.values()], axis=0)
    assert np.isclose(np.ptp(body_pts[:, 0]) * 1000.0, 66.0, atol=0.6)
    assert np.isclose(np.ptp(all_pts[:, 2]) * 1000.0, 226.0, atol=0.5)
    assert 505.0 < geo["water_ml"] < 580.0


def test_label_artwork_dimensions_and_contrast():
    fanta_im = make_fanta_can.render_label_image()
    assert fanta_im.size == make_fanta_can.TEX_SIZE
    arr = np.asarray(fanta_im, dtype=np.float32)
    # Bright orange dominant hue: R >> G > B
    assert arr[..., 0].mean() > 190.0
    assert arr[..., 0].mean() > arr[..., 1].mean() > arr[..., 2].mean()

    genki_im = make_genki_bottle.render_label_image()
    assert genki_im.size == make_genki_bottle.TEX_SIZE
    g_arr = np.asarray(genki_im, dtype=np.float32)
    # Bright white/blush-pink shrink sleeve with crisp dark ink & peach artwork contrast
    assert g_arr.mean() > 140.0
    assert g_arr.std() > 45.0

    nongfu_im = make_nongfu_green_bottle.render_label_image()
    assert nongfu_im.size == make_nongfu_green_bottle.TEX_SIZE
    n_arr = np.asarray(nongfu_im, dtype=np.float32)
    # Upper white half bright, lower emerald-green half strongly green-dominant (G >> R, G > B)
    upper = n_arr[50:480]
    lower = n_arr[600:920]
    assert upper.mean() > 210.0
    assert lower[..., 1].mean() > lower[..., 0].mean() + 50.0


def test_usdz_generation_and_roundtrip(tmp_path: Path):
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")

    fanta_dir = make_fanta_can.generate(tmp_path / "Rigid")
    genki_dir = make_genki_bottle.generate(tmp_path / "Rigid")
    nongfu_dir = make_nongfu_green_bottle.generate(tmp_path / "Rigid")

    for asset_dir, expected_mass, expected_keys in (
        (fanta_dir, make_fanta_can.SEALED_MASS_KG, {"直径", "高度"}),
        (genki_dir, make_genki_bottle.FULL_MASS_KG, {"高度", "瓶身最大直径", "腰部直径", "瓶盖直径"}),
        (nongfu_dir, make_nongfu_green_bottle.SEALED_MASS_KG, {"高度", "底部最大直径", "瓶盖直径"}),
    ):
        usdz = asset_dir / "object.usdz"
        assert usdz.is_file()
        with zipfile.ZipFile(usdz) as zf:
            names = set(zf.namelist())
            assert "object.usdc" in names
            assert "textures/label.png" in names

        stage = Usd.Stage.Open(str(usdz))
        assert stage.GetDefaultPrim().GetPath() == "/root"
        meshes = [p.GetPath().pathString for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        assert meshes[0] == "/root/visual/model"

        meta = json.loads((asset_dir / "metadata.json").read_text())
        assert np.isclose(meta["physics"]["mass"], expected_mass)
        assert set(meta["measurements_mm"].keys()) == expected_keys
        desc = json.loads((asset_dir / "description.json").read_text())
        assert desc["uuid"] == meta["uuid"]
