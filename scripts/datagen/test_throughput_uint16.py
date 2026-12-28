"""Regression tests for uint16 (mm) depth storage, async write_trajectory, imaging.perturb, and throughput fixes."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env.observation_manager import imaging  # noqa: E402
from scripts.datagen import collect, depth_video, export, run_batch  # noqa: E402


def _load_obs_manager_cls():
    """Import ObsManager on pure-CPU hosts without torch by stubbing DescManager."""
    if "env.observation_manager.obs_manager" in sys.modules:
        return sys.modules["env.observation_manager.obs_manager"].ObsManager
    stub = types.ModuleType("env.description_manager.desc_manager")

    class _DummyDesc:
        def __init__(self, *args, **kwargs):
            pass

    stub.DescManager = _DummyDesc
    prev = sys.modules.get("env.description_manager.desc_manager")
    sys.modules["env.description_manager.desc_manager"] = stub
    try:
        from env.observation_manager.obs_manager import ObsManager

        return ObsManager
    finally:
        if prev is None:
            sys.modules.pop("env.description_manager.desc_manager", None)
        else:
            sys.modules["env.description_manager.desc_manager"] = prev


def test_uint16_mm_and_legacy_float32_dual_format_export(tmp_path: Path):
    """Both native uint16 (mm) and legacy float32 (m) HDF5 depth streams must pass check_raw & convert identically."""
    depth_m = np.array(
        [[[0.0, 0.5124, 1.2346], [-0.2, np.nan, np.inf]], [[2.0, 65.535, 99.0], [0.001, 0.75, 1.5]]],
        dtype=np.float32,
    )
    expected_mm = np.array(
        [[[0, 512, 1235], [0, 0, 0]], [[2000, 65535, 65535], [1, 750, 1500]]],
        dtype=np.uint16,
    )

    quantized = collect.depth_m_to_uint16_mm(depth_m)
    assert quantized.dtype == np.uint16
    np.testing.assert_array_equal(quantized, expected_mm)

    # export.depth_hdf5_to_uint16_mm must NOT re-multiply uint16 mm by 1000
    np.testing.assert_array_equal(export.depth_hdf5_to_uint16_mm(quantized, unit="mm"), expected_mm)
    np.testing.assert_array_equal(export.depth_m_to_uint16_mm(quantized), expected_mm)
    np.testing.assert_array_equal(export.depth_hdf5_to_uint16_mm(depth_m, unit="m"), expected_mm)

    with pytest.raises(ValueError, match="uint16"):
        export.depth_hdf5_to_uint16_mm(depth_m, unit="mm")
    with pytest.raises(ValueError, match="floating"):
        export.depth_hdf5_to_uint16_mm(quantized, unit="m")

    # Verify collect._write_depth_streams writes lossless FFV1 gray16le .mkv streams and _check_depth_hdf5 accepts
    # new ffv1_mkv streams plus legacy 3D uint16 (mm) and legacy 3D float32 (m) datasets, rejecting mismatches.
    q = {"frames": 2, "depth": {"cameras": ["cam_head"], "shapes": {"cam_head": [2, 3]}}}
    h5_ffv1_u16 = tmp_path / "ffv1_u16.hdf5"
    with h5py.File(h5_ffv1_u16, "w") as f:
        collect._write_depth_streams(f, {"cam_head": {"depths": quantized}}, 2)
    with h5py.File(h5_ffv1_u16, "r") as f:
        ds = f["vision/cam_head/depths"]
        assert ds.ndim == 1 and ds.dtype == np.uint8
        assert ds.attrs["encoding"] == "ffv1_mkv"
        assert ds.attrs["codec"] == "ffv1"
        assert ds.attrs["pix_fmt"] == "gray16le"
        assert ds.attrs["unit"] == "mm"
        assert np.isclose(float(ds.attrs["depth_scale"]), 0.001)
        np.testing.assert_array_equal(depth_video.read_hdf5_depth_uint16(ds), expected_mm)
        export._check_depth_hdf5(f, h5_ffv1_u16, q)

    h5_ffv1_f32 = tmp_path / "ffv1_f32.hdf5"
    with h5py.File(h5_ffv1_f32, "w") as f:
        collect._write_depth_streams(f, {"cam_head": {"depths": depth_m}}, 2)
    with h5py.File(h5_ffv1_f32, "r") as f:
        ds = f["vision/cam_head/depths"]
        assert ds.attrs["encoding"] == "ffv1_mkv"
        np.testing.assert_array_equal(depth_video.read_hdf5_depth_uint16(ds), expected_mm)
        export._check_depth_hdf5(f, h5_ffv1_f32, q)

    # Legacy 3D uint16 (mm) and legacy 3D float32 (m) HDF5 datasets remain valid
    h5_legacy_u16 = tmp_path / "legacy_u16.hdf5"
    with h5py.File(h5_legacy_u16, "w") as f:
        ds = f.create_dataset("vision/cam_head/depths", data=quantized, compression="lzf", shuffle=True)
        ds.attrs["unit"] = "mm"
        ds.attrs["depth_scale"] = 0.001
    with h5py.File(h5_legacy_u16, "r") as f:
        export._check_depth_hdf5(f, h5_legacy_u16, q)
        np.testing.assert_array_equal(depth_video.read_hdf5_depth_uint16(f["vision/cam_head/depths"]), expected_mm)

    h5_f32 = tmp_path / "f32.hdf5"
    with h5py.File(h5_f32, "w") as f:
        ds = f.create_dataset("vision/cam_head/depths", data=depth_m.astype(np.float32))
        ds.attrs["unit"] = "m"
    with h5py.File(h5_f32, "r") as f:
        assert f["vision/cam_head/depths"].dtype == np.float32
        export._check_depth_hdf5(f, h5_f32, q)
        np.testing.assert_array_equal(depth_video.read_hdf5_depth_uint16(f["vision/cam_head/depths"]), expected_mm)

    # Mismatched float32 + unit='mm' must be rejected
    with h5py.File(h5_f32, "r+") as f:
        f["vision/cam_head/depths"].attrs["unit"] = "mm"
    with h5py.File(h5_f32, "r") as f, pytest.raises(ValueError, match="float32 depth must have unit 'm'"):
        export._check_depth_hdf5(f, h5_f32, q)


def test_async_episode_writer_ordering_backpressure_and_errors():
    """Single-slot _AsyncEpisodeWriter enforces <=1 in-flight, strict order, flush, and error propagation."""
    writer = collect._AsyncEpisodeWriter()
    events = []
    in_flight = 0
    max_in_flight = 0
    lock = threading.Lock()

    def make_task(idx: int):
        def _run():
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            time.sleep(0.03)
            events.append(idx)
            with lock:
                in_flight -= 1

        return _run

    try:
        writer.submit(make_task(1))
        writer.submit(make_task(2))
        writer.submit(make_task(3))
        writer.flush()
        assert events == [1, 2, 3]
        assert max_in_flight == 1

        def _boom():
            raise RuntimeError("disk full")

        writer.submit(_boom)
        with pytest.raises(RuntimeError, match="disk full"):
            writer.flush()
    finally:
        writer.close()


def test_imaging_perturb_matches_reference():
    """Optimized in-place float32 imaging.perturb must match the reference formula within <= 1 uint8 LSB."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    spec = {"brightness": 1.15, "contrast": 0.9, "saturation": 1.25, "blur": 0.6, "noise": 0.02, "seed": 7}
    out = imaging.perturb(rgb, spec, "cam_head", 3)
    assert out.dtype == np.uint8 and out.shape == rgb.shape

    # Reference implementation (pre-optimization)
    import zlib

    from scipy import ndimage

    img = np.asarray(rgb, dtype=np.float32) / 255.0
    img = img * spec["brightness"]
    mean = float(img.mean())
    img = (img - mean) * spec["contrast"] + mean
    gray = (img @ imaging.LUMA)[..., None]
    img = gray + (img - gray) * spec["saturation"]
    img = ndimage.gaussian_filter(img, sigma=(spec["blur"], spec["blur"], 0))
    rng_ref = np.random.default_rng([7, 3, zlib.crc32(b"cam_head")])
    img = img + rng_ref.standard_normal(img.shape, dtype=np.float32) * spec["noise"]
    ref = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    assert int(np.abs(out.astype(np.int16) - ref.astype(np.int16)).max()) <= 1


def test_obs_manager_depth_override_and_tactile_gate(monkeypatch):
    """OFW_COLLECT_DEPTH_OVERRIDE restricts depth cameras even when YAML depth=True; TACTILE=0 skips calls."""
    ObsManager = _load_obs_manager_cls()
    monkeypatch.setenv("OFW_COLLECT_DEPTH_OVERRIDE", "cam_head")
    monkeypatch.setenv("OFW_COLLECT_TACTILE", "0")
    om = ObsManager(
        {"collect_freq": 30, "robot": {"joint_states": False, "world_ee_state": False}, "vision": {"depth": True}},
        1,
        1 / 300,
        "t",
        {},
    )
    assert om._wants_depth_for("cam_head") is True
    assert om._wants_depth_for("cam_head_right") is False
    assert om.collect_tactile is False

    called = {"tactile": 0}
    om.camera_manager = None
    om.capture_manager = None
    om.instruction = ["x"]
    om.robot_manager = SimpleNamespace(
        robot_list=[SimpleNamespace(type="target", robot_type="arm", arm_name="l", gripper_name="lg")],
        get_gripper_force=lambda robot, env_idx_list: None,
        get_tactile_contact=lambda robot, env_idx_list: called.__setitem__("tactile", called["tactile"] + 1),
    )
    om.get_obs([0])
    assert called["tactile"] == 0

    # Override=0 turns off all depth even when YAML depth=True
    monkeypatch.setenv("OFW_COLLECT_DEPTH_OVERRIDE", "0")
    om_off = ObsManager({"collect_freq": 30, "vision": {"depth": True}}, 1, 1 / 300, "t", {})
    assert om_off.collect_depth is False
    assert om_off._wants_depth_for("cam_head") is False


def test_run_batch_threads_one():
    assert run_batch.THREADS == {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }


def test_dense_depth_is_bit_exact_on_float32_patterns_and_half_mm_ties():
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2**32, 50000, dtype=np.uint32).view(np.float32)
    half_mm = (np.arange(65536, dtype=np.float32) + 0.5) / 1000
    src = np.concatenate((bits, half_mm, np.array([np.nan, np.inf, -np.inf, -0.0], dtype=np.float32)))[::-1]
    original = src.tobytes()
    with np.errstate(over="ignore", invalid="ignore"):
        expected = np.zeros(src.shape, dtype=np.uint16)
        valid = np.isfinite(src) & (src > 0)
        expected[valid] = np.clip(np.rint(src[valid] * 1000), 0, 65535).astype(np.uint16)
        np.testing.assert_array_equal(collect.depth_m_to_uint16_mm(src), expected)
    assert src.tobytes() == original
