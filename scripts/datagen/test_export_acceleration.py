"""Tests for export.py acceleration: parallel check/verify, streaming Parquet+PyAV verify,
lossless fast 16-bit depth PNG compression, selective HDF5 loading, SVT-AV1 thread budgeting,
av1_nvenc option translation, NVMe scratch staging, and unit-level merge_shards.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import export  # noqa: E402


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _encode_depth_png(depth_u16: np.ndarray, compress_level: int = 1) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(depth_u16, dtype=np.uint16)).save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def _write_test_episode(
    path: Path,
    *,
    ep_seed: int,
    frames: int = 8,
    hw: tuple[int, int] = (32, 32),
    cameras: tuple[str, ...] = ("cam_head", "cam_left_wrist"),
    env_cfg: str = "g1d_beans_rigid_collect",
    include_depth: bool = True,
    include_extra_unused_streams: bool = False,
    include_tactile: bool = False,
    corrupt_frame: int | None = None,
) -> tuple[dict, dict[str, list[np.ndarray]], dict[str, np.ndarray]]:
    """Write a realistic HDF5 episode and return `(quality, rgb_by_raw_cam, depth_u16_by_raw_cam)`."""
    h, w = hw
    rng = np.random.default_rng(ep_seed)
    rgb_by_cam: dict[str, list[np.ndarray]] = {}
    depth_by_cam: dict[str, np.ndarray] = {}

    with h5py.File(path, "w") as f:
        f.create_dataset("instruction", data=np.bytes_(b"pour beans into the cup"))
        for group, offset in (("state", 0.0), ("action", 0.1)):
            f.create_dataset(
                f"{group}/left_arm_joint_states",
                data=(rng.normal(offset, 0.2, size=(frames, 7))).astype(np.float32),
            )
            f.create_dataset(
                f"{group}/left_ee_joint_states",
                data=np.full((frames, 1), 0.5 + offset, dtype=np.float32),
            )
            f.create_dataset(
                f"{group}/right_arm_joint_states",
                data=(rng.normal(-offset, 0.2, size=(frames, 7))).astype(np.float32),
            )
            f.create_dataset(
                f"{group}/right_ee_joint_states",
                data=np.full((frames, 1), 0.2 + offset, dtype=np.float32),
            )
        for ci, cam in enumerate(cameras):
            frames_rgb = []
            jpegs = []
            for t in range(frames):
                base_val = (40 + 25 * ci + 7 * ep_seed + 11 * t) % 220
                img = np.full((h, w, 3), base_val, dtype=np.uint8)
                img[:, :, 1] = (base_val + 30) % 255
                frames_rgb.append(img)
                raw_jpg = _encode_jpeg(img)
                if corrupt_frame is not None and ci == 0 and t == corrupt_frame:
                    raw_jpg = raw_jpg[:-6]  # strip EOI -> corrupt
                jpegs.append(raw_jpg)
            rgb_by_cam[cam] = frames_rgb
            max_len = max(len(b) for b in jpegs) + 4
            arr = np.zeros((frames,), dtype=f"S{max_len}")
            for t, b in enumerate(jpegs):
                arr[t] = b
            f.create_dataset(f"vision/{cam}/colors", data=arr)
            if include_depth:
                d_u16 = ((ep_seed * 100 + ci * 500 + np.arange(frames * h * w)) % 65536).astype(np.uint16)
                d_u16 = d_u16.reshape(frames, h, w)
                d_u16[0, 0, 0] = 0
                d_u16[0, 0, 1] = 32768
                d_u16[0, 0, 2] = 65535
                ds = f.create_dataset(f"vision/{cam}/depths", data=d_u16, dtype=np.uint16)
                ds.attrs["unit"] = "mm"
                depth_by_cam[cam] = d_u16

        if include_extra_unused_streams:
            unused_jpg = _encode_jpeg(np.full((h, w, 3), 123, dtype=np.uint8))
            f.create_dataset(
                "vision/cam_unused/colors", data=np.asarray([unused_jpg] * frames, dtype=f"S{len(unused_jpg) + 2}")
            )
            f.create_dataset("privileged/heavy_blob", data=np.zeros((frames, 64, 64), dtype=np.float32))
            f.create_dataset("affordance_2d/cam_head/heatmap_uint8", data=np.zeros((frames, 16, 16), dtype=np.uint8))

        if include_tactile:
            grp_p = f.create_group(export.TACTILE_PHYSX_GROUP)
            ds_fw = grp_p.create_dataset("force_world_n", data=np.full((frames, 2, 3), 1.5, dtype=np.float32))
            ds_fw.attrs["unit"] = "N"
            ds_fw.attrs["link_names"] = json.dumps(["tip_a", "tip_b"])
            ds_fn = grp_p.create_dataset("force_norm_n", data=np.full((frames, 2), 2.5, dtype=np.float32))
            ds_fn.attrs["unit"] = "N"
            ds_fn.attrs["link_names"] = json.dumps(["tip_a", "tip_b"])
            grp_t = f.create_group(export.TACTILE_TACMAP_GROUP)
            ds_tu = grp_t.create_dataset("depth_uint8", data=np.full((frames, 2, 4, 4), 7, dtype=np.uint8))
            ds_tu.attrs["unit"] = "vendor_uint8"
            ds_tu.attrs["mode"] = "official_tacmap_depth"
            ds_tu.attrs["force_conversion_prohibited"] = True
            ds_tu.attrs["link_names"] = json.dumps(["tip_a", "tip_b"])

    quality = {
        "accepted": True,
        "frames": frames,
        "hold_frames": 2,
        "stable_frames": 2,
        "fps": 30,
        "task": "g1d_pour_beans_plus",
        "plugin": "g1d_pour_beans_plus_v3",
        "acceptance_version": "plus_v3",
        "env_cfg": env_cfg,
        "config_name": "g1d",
        "physics_dt": 1 / 600,
        "instruction": "pour beans into the cup",
        "layout_seed": 4100 + ep_seed,
        "layout_id": ep_seed,
        "planned_poses": {"cup": ([0.1 * ep_seed, 0.2, 0.8], [1.0, 0.0, 0.0, 0.0])},
        "cameras": list(cameras),
        "state_keys": list(export.STANDARD_STATE_KEYS),
    }
    if include_depth:
        quality["depth"] = {
            "cameras": list(cameras),
            "unit": "mm",
            "dtype": "uint16",
            "shapes": {c: [h, w] for c in cameras},
        }
    if include_tactile:
        quality["tactile"] = {
            "physx_elastomer_force": {"channels": 2, "link_names": ["tip_a", "tip_b"]},
            "official_tacmap_depth": {
                "channels": 2,
                "shape_hw": [4, 4],
                "link_names": ["tip_a", "tip_b"],
                "units": {"depth_uint8": "vendor_uint8"},
            },
        }
    return quality, rgb_by_cam, depth_by_cam


# =====================================================================
# 1. Parallel check_raw_episodes & fast valid_jpeg
# =====================================================================


def test_valid_jpeg_fast_path_and_edge_cases():
    assert export.valid_jpeg(b"\xff\xd8\xff\xd9") is True
    assert export.valid_jpeg(b"\xff\xd8payload\xff\xd9") is True
    assert export.valid_jpeg(b"\xff\xd8payload\xff\xd9\x00\x00\x00") is True
    assert export.valid_jpeg(bytearray(b"\xff\xd8abc\xff\xd9")) is True
    assert export.valid_jpeg(memoryview(b"\xff\xd8abc\xff\xd9\x00")) is True
    assert export.valid_jpeg(np.bytes_(b"\xff\xd8abc\xff\xd9")) is True
    assert export.valid_jpeg(b"") is False
    assert export.valid_jpeg(b"\xff\xd8\xff") is False
    assert export.valid_jpeg(b"\xff\xd8truncated\x00\x00") is False
    assert export.valid_jpeg(b"\x00\xff\xd8abc\xff\xd9") is False


def test_check_raw_episodes_parallel_pass_and_deterministic_errors(tmp_path: Path):
    chosen = []
    for i in range(10):
        p = tmp_path / f"episode_{i:06d}.hdf5"
        q, _, _ = _write_test_episode(p, ep_seed=i, frames=4)
        chosen.append((p, q))

    # Parallel pass with explicit workers=2
    export.check_raw_episodes(chosen, require_depth=True, workers=2)

    # Corrupt JPEG in episode 7 must raise deterministically under parallel execution
    bad_p = tmp_path / "episode_000007.hdf5"
    bad_q, _, _ = _write_test_episode(bad_p, ep_seed=7, frames=4, corrupt_frame=2)
    chosen[7] = (bad_p, bad_q)
    with pytest.raises(ValueError, match="episode_000007.hdf5 cam_head frame 2: truncated or corrupt JPEG"):
        export.check_raw_episodes(chosen, require_depth=True, workers=2)

    # Missing file earlier in list (episode 3) must raise FileNotFoundError first in order
    chosen[3] = (tmp_path / "missing_000003.hdf5", chosen[3][1])
    with pytest.raises(FileNotFoundError, match="missing_000003.hdf5"):
        export.check_raw_episodes(chosen, require_depth=True, workers=2)


# =====================================================================
# 2. Lossless 16-bit depth PNG compress_level=1 patch
# =====================================================================


def test_patch_depth_png_compress_level_lossless_and_scoped(tmp_path: Path):
    orig_save = getattr(Image.Image, "_ofw_orig_save", Image.Image.save)
    observed: list[tuple[str, str | None, dict]] = []

    def spy_save(self, fp, format=None, **params):
        observed.append((self.mode, format, dict(params)))
        return orig_save(self, fp, format=format, **params)

    try:
        Image.Image._ofw_orig_save = spy_save
        Image.Image.save = spy_save

        export.patch_depth_png_compress_level(1)
        export.patch_depth_png_compress_level(2)  # re-patching wraps _ofw_orig_save, not itself
        export.patch_depth_png_compress_level(1)

        depth = np.array([[0, 1, 1234, 32767], [32768, 40000, 65534, 65535]], dtype=np.uint16)
        im_depth = export.depth_uint16_to_pil(depth)

        # Case 1: BytesIO with format="PNG" -> injects compress_level=1
        buf = io.BytesIO()
        im_depth.save(buf, format="PNG")
        assert observed[-1] == ("I;16", "PNG", {"compress_level": 1})
        buf.seek(0)
        assert np.array_equal(export.decode_lerobot_depth_uint16(Image.open(buf)), depth)

        # Case 2: file path ending in .png with format=None -> injects compress_level=1
        png_path = tmp_path / "depth_0.png"
        im_depth.save(png_path)
        assert observed[-1] == ("I;16", None, {"compress_level": 1})
        assert np.array_equal(export.decode_lerobot_depth_uint16(Image.open(png_path)), depth)

        # Case 3: explicit compress_level=6 (as LeRobot 0.4.4 passes for dtype=="image") is overridden for depth PNGs
        im_depth.save(io.BytesIO(), format="PNG", compress_level=6)
        assert observed[-1][2]["compress_level"] == 1

        # Case 4: RGB image is untouched (both with and without explicit compress_level)
        rgb_im = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8), mode="RGB")
        rgb_im.save(io.BytesIO(), format="PNG", compress_level=6)
        assert observed[-1][2]["compress_level"] == 6
        rgb_im.save(io.BytesIO(), format="PNG")
        assert "compress_level" not in observed[-1][2]

        with pytest.raises(ValueError, match="0..9"):
            export.patch_depth_png_compress_level(10)
        with pytest.raises(ValueError, match="0..9"):
            export.patch_depth_png_compress_level(-1)
    finally:
        Image.Image.save = orig_save
        Image.Image._ofw_orig_save = orig_save


# =====================================================================
# 3. Selective HDF5 loader, fast resolution probe, and depth+asymmetric patch_converter
# =====================================================================


def test_load_hdf5_selective_and_fast_probe_skip_unused_streams(tmp_path: Path):
    h5 = tmp_path / "ep0.hdf5"
    _write_test_episode(
        h5,
        ep_seed=1,
        frames=6,
        hw=(24, 32),
        cameras=("cam_head", "cam_left_wrist"),
        include_depth=True,
        include_extra_unused_streams=True,
        include_tactile=True,
    )

    decode_calls: list[int] = []

    def spy_decode(val):
        arr = np.asarray(val)
        if arr.ndim == 0:
            decode_calls.append(1)
            return np.asarray(Image.open(io.BytesIO(bytes(val).rstrip(b"\x00"))), dtype=np.uint8)
        decode_calls.append(len(arr))
        return np.stack(
            [np.asarray(Image.open(io.BytesIO(bytes(b).rstrip(b"\x00"))), dtype=np.uint8) for b in arr], axis=0
        )

    candidates = {"cam_high": [("vision", "cam_head", "colors")]}
    loaded = export.load_hdf5_selective(h5, camera_candidates=candidates, decode_images=True, decode_fn=spy_decode)

    assert loaded["instruction"] == "pour beans into the cup"
    assert set(loaded["vision"].keys()) == {"cam_head"}
    assert "depths" not in loaded["vision"]["cam_head"]
    assert "cam_left_wrist" not in loaded["vision"]
    assert "cam_unused" not in loaded["vision"]
    assert "privileged" not in loaded
    assert "affordance_2d" not in loaded
    assert "tactile" not in loaded
    assert loaded["vision"]["cam_head"]["colors"].shape == (6, 24, 32, 3)
    assert decode_calls == [6]

    # Fast resolution probe must decode only 1 single frame (not all 6)
    decode_calls.clear()
    hw = export._probe_raw_image_hw_fast(
        [("b", "t", "e", tmp_path, [h5])],
        camera_candidates=candidates,
        decode_fn=spy_decode,
        default_hw=(480, 640),
    )
    assert hw == (24, 32)
    assert decode_calls == [1]


def test_patch_converter_supports_asymmetric_and_depth_together(tmp_path: Path):
    h5 = tmp_path / "asym_depth.hdf5"
    _write_test_episode(h5, ep_seed=3, frames=3, hw=(16, 24), cameras=("cam_head",), include_depth=True)

    created_features = {}
    recorded_frames = []

    class _FakeDataset:
        def add_frame(self, frame):
            recorded_frames.append(frame)

        def save_episode(self):
            pass

    class _FakeLR:
        @staticmethod
        def create(**kwargs):
            created_features.update(kwargs["features"])
            return _FakeDataset()

    conv = SimpleNamespace(
        CAMERA_CANDIDATES={},
        DEFAULT_IMAGE_HEIGHT=16,
        DEFAULT_IMAGE_WIDTH=24,
        DEFAULT_DATASET_CONFIG=SimpleNamespace(
            use_videos=True,
            tolerance_s=1e-4,
            image_writer_processes=0,
            image_writer_threads=2,
            streaming_encoding=False,
            video_backend="pyav",
            vcodec="libsvtav1",
        ),
        HF_LEROBOT_HOME=str(tmp_path),
        LeRobotDataset=_FakeLR,
        _dims_from_robot_action_info=lambda info: [8, 8],
        _build_motor_names_from_dims=lambda dims: (
            [f"left_joint_{i}" for i in range(dims[0])] + [f"right_joint_{i}" for i in range(dims[1])]
        ),
        _get_nested=lambda data, group, key: data[group][key],
        _concat_state_parts=lambda parts, group: np.concatenate([arr for _, arr in parts], axis=1),
        _extract_qpos=lambda data: None,
        _extract_action=lambda data: None,
        _choose_instruction=lambda data: "move and pour",
        _find_camera_array=lambda data, cam, h, w: np.zeros((3, h, w, 3), dtype=np.uint8),
        load=lambda path, **kw: {
            "state": {
                "left_arm_joint_states": np.zeros((3, 7), dtype=np.float32),
                "left_ee_joint_states": np.zeros((3, 1), dtype=np.float32),
                "right_arm_joint_states": np.zeros((3, 7), dtype=np.float32),
                "right_ee_joint_states": np.zeros((3, 1), dtype=np.float32),
                "base_velocitys": np.zeros((3, 2), dtype=np.float32),
                "base_poses": np.zeros((3, 3), dtype=np.float32),
            },
            "action": {
                "left_arm_joint_states": np.zeros((3, 7), dtype=np.float32),
                "left_ee_joint_states": np.zeros((3, 1), dtype=np.float32),
                "right_arm_joint_states": np.zeros((3, 7), dtype=np.float32),
                "right_ee_joint_states": np.zeros((3, 1), dtype=np.float32),
                "base_velocitys": np.zeros((3, 2), dtype=np.float32),
            },
        },
        create_empty_dataset=None,
        convert_one=None,
    )

    state_keys = [*export.STANDARD_STATE_KEYS, "base_velocity", "base_pose"]
    action_keys = [*export.STANDARD_STATE_KEYS, "base_velocity"]
    export.patch_converter(
        conv,
        cameras=["cam_head"],
        state_keys=state_keys,
        action_keys=action_keys,
        depth_cameras=["cam_head"],
    )
    target_dims = conv._dims_from_robot_action_info({})
    motors = conv._build_motor_names_from_dims(target_dims)
    ds = conv.create_empty_dataset("demo", "unified_robot", motors, 30, image_height=16, image_width=24)
    assert created_features["observation.state"]["shape"] == (21,)
    assert created_features["action"]["shape"] == (18,)
    assert created_features["observation.depth.cam_high"]["shape"] == (1, 16, 24)

    conv.convert_one(h5, ds, "RoboDojo", "v1.0", target_dims, target_dims, 16, 24)
    assert len(recorded_frames) == 3
    assert "observation.depth.cam_high" in recorded_frames[0]
    assert recorded_frames[0]["observation.depth.cam_high"].mode == "I;16"


# =====================================================================
# 4. SVT-AV1 thread budgeting, image writer budget, & av1_nvenc patching
# =====================================================================


def test_av1_threads_and_image_writer_budget():
    assert (
        export.compute_av1_threads(workers=1, cameras=["cam_head", "cam_left_wrist", "cam_right_wrist"], cpus=16) == 4
    )
    assert export.compute_av1_threads(workers=4, cameras=3, cpus=32) == 2
    assert export.compute_av1_threads(workers=16, cameras=3, cpus=64) == 1
    assert export.compute_av1_threads(workers=8, cameras=2, cpus=64) == 4
    assert export.compute_av1_threads(workers=8, cameras=3, cpus=2) == 1

    assert export.compute_image_writer_budget(workers=4, has_depth=False, cpus=32) == (0, 0)
    assert export.compute_image_writer_budget(workers=8, has_depth=True, cpus=32) == (0, 4)
    assert export.compute_image_writer_budget(workers=1, has_depth=True, cpus=32) == (0, 16)

    assert export._merge_svtav1_params(None, lp=2) == "lp=2"
    assert export._merge_svtav1_params("fast-decode=0", lp=3) == "fast-decode=0:lp=3"
    assert export._merge_svtav1_params("lp=12:fast-decode=1", lp=2) == "fast-decode=1:lp=2"
    with pytest.raises(ValueError, match="lp must be >= 1"):
        export._merge_svtav1_params(None, lp=0)

    nv = export._normalize_av1_nvenc_options({"g": "2", "crf": "18", "preset": "8", "svtav1-params": "fast-decode=0"})
    assert nv == {"g": "2", "rc": "constqp", "qp": "18", "preset": "p4"}
    nv_keep = export._normalize_av1_nvenc_options({"g": "2", "qp": "20", "preset": "p6"})
    assert nv_keep == {"g": "2", "qp": "20", "preset": "p6"}


def test_patch_av_encoder_options_with_readonly_cython_like_container():
    class _ReadOnlyStream:
        def __init__(self, codec_name, rate, options):
            self.codec_name = codec_name
            self.rate = rate
            self.options = options
            self.thread_count = 0

    class _ReadOnlyContainer:
        """Simulates Cython OutputContainer whose attributes cannot be monkey-patched."""

        __slots__ = ("mode", "streams_created", "closed")

        def __init__(self, mode):
            self.mode = mode
            self.streams_created = []
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True
            return False

        def add_stream(self, codec_name, rate=None, options=None):
            st = _ReadOnlyStream(codec_name, rate, options)
            self.streams_created.append(st)
            return st

    created_containers: list[_ReadOnlyContainer] = []

    def fake_open(file, mode="r", *args, **kwargs):
        c = _ReadOnlyContainer(mode)
        created_containers.append(c)
        return c

    fake_av = SimpleNamespace(open=fake_open)

    # 1. SVT-AV1 lp=2 works both via add_stream(options=...) and post-creation stream.options = ...
    export.patch_av_encoder_options(fake_av, av1_threads=2, vcodec="libsvtav1")
    with fake_av.open("out.mp4", "w") as out:
        st1 = out.add_stream("libsvtav1", 30, options={"crf": "18", "svtav1-params": "fast-decode=0"})
        assert st1.thread_count == 2
        st2 = out.add_stream("libsvtav1", rate=30)
        st2.options = {"crf": "18", "g": "2"}
        st_audio = out.add_stream("aac", 44100)
        assert st_audio.codec_name == "aac"

    raw_c = created_containers[-1]
    assert raw_c.closed is True
    assert raw_c.streams_created[0].options["svtav1-params"] == "fast-decode=0:lp=2"
    assert raw_c.streams_created[1].options["svtav1-params"] == "lp=2"
    assert raw_c.streams_created[2].codec_name == "aac"

    # Read mode is completely unwrapped
    rd = fake_av.open("in.mp4", "r")
    assert isinstance(rd, _ReadOnlyContainer)

    # 2. Re-patch with av1_nvenc translates libsvtav1 -> av1_nvenc + constqp
    export.patch_av_encoder_options(fake_av, av1_threads=None, vcodec="av1_nvenc")
    with fake_av.open("out_nv.mp4", "w") as out_nv:
        st_nv = out_nv.add_stream("libsvtav1", 30, options={"crf": "18", "preset": "8", "g": "2"})
        st_nv.options = {"crf": "18", "preset": "8", "g": "2", "svtav1-params": "fast-decode=0"}
    nv_stream = created_containers[-1].streams_created[0]
    assert nv_stream.codec_name == "av1_nvenc"
    assert nv_stream.options == {"rc": "constqp", "qp": "18", "preset": "p4", "g": "2"}


def test_patch_streaming_encoder_av1_threads_and_nvenc_allowlist_fallback():
    class _StrictEncoder:
        def __init__(self, vcodec="libsvtav1"):
            if vcodec not in ("libsvtav1", "h264_nvenc"):
                raise ValueError(f"Unsupported vcodec {vcodec}")
            self.vcodec = vcodec
            self.preset = 12
            self.queue_maxsize = 30

    export.patch_streaming_encoder(_StrictEncoder, av1_preset=8, av1_threads=2)
    e1 = _StrictEncoder()
    assert (e1.vcodec, e1.preset, e1.queue_maxsize, e1._ofw_av1_threads) == (
        "libsvtav1",
        8,
        export.DEFAULT_ENCODER_QUEUE_MAXSIZE,
        2,
    )

    export.patch_streaming_encoder(_StrictEncoder, av1_preset=8, vcodec="av1_nvenc")
    e2 = _StrictEncoder(vcodec="av1_nvenc")
    assert (e2.vcodec, e2._ofw_target_vcodec, e2.preset, e2.queue_maxsize) == (
        "libsvtav1",
        "av1_nvenc",
        8,
        export.DEFAULT_ENCODER_QUEUE_MAXSIZE,
    )
    e3 = _StrictEncoder("av1_nvenc")
    assert (e3.vcodec, e3._ofw_target_vcodec, e3.queue_maxsize) == (
        "libsvtav1",
        "av1_nvenc",
        export.DEFAULT_ENCODER_QUEUE_MAXSIZE,
    )

    with pytest.raises(ValueError, match="Unsupported vcodec"):
        export._check_vcodec_available("vp9")


def test_av_encoder_codec_context_inplace_mutation_and_patch_restore():
    class _FakeCC:
        def __init__(self):
            self.options = {}
            self.thread_count = 0
            self.opened = False

        def open(self):
            self.opened = True

    class _FakeStream:
        def __init__(self, codec_name):
            self.codec_name = codec_name
            self.codec_context = _FakeCC()
            self.options = {}
            self.thread_count = 0
            self.encoded_frames = 0

        def encode(self, frame=None):
            self.encoded_frames += 1
            return []

    class _FakeContainer:
        def __init__(self):
            self.streams = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def add_stream(self, codec_name, rate=None, options=None, template=None):
            st = _FakeStream(codec_name)
            if options is not None:
                st.options = dict(options)
            self.streams.append(st)
            return st

    containers: list[_FakeContainer] = []
    fake_av = SimpleNamespace(open=lambda f, mode="r": containers.append(_FakeContainer()) or containers[-1])

    # 1. codec_context.options assignment + open() + in-place mutation before encode()
    export.patch_av_encoder_options(fake_av, av1_threads=3, vcodec="libsvtav1")
    with fake_av.open("a.mp4", "w") as out:
        st1 = out.add_stream("libsvtav1", rate=30)
        assert st1.codec_context.thread_count == 3
        st1.codec_context.options = {"crf": "18", "g": "2"}
        assert containers[-1].streams[0].codec_context.options["svtav1-params"] == "lp=3"
        st2 = out.add_stream("libsvtav1", rate=30)
        st2.options["crf"] = "18"  # in-place dict mutation
        st2.encode(None)
        assert containers[-1].streams[1].options["svtav1-params"] == "lp=3"

    # 2. av1_nvenc end-to-end with codec_context.options and in-place mutation
    export.patch_av_encoder_options(fake_av, av1_threads=None, vcodec="av1_nvenc")
    with fake_av.open("b.mp4", "w") as out:
        st_nv = out.add_stream("libsvtav1", rate=30)
        st_nv.codec_context.options["crf"] = "18"
        st_nv.codec_context.options["preset"] = "8"
        st_nv.codec_context.options["g"] = "2"
        st_nv.codec_context.open()
    nv_cc = containers[-1].streams[0].codec_context
    assert nv_cc.opened is True
    assert nv_cc.options == {"rc": "constqp", "qp": "18", "preset": "p4", "g": "2"}

    # 3. Calling patch_av_encoder_options with no active override restores raw av.open
    export.patch_av_encoder_options(fake_av, av1_threads=None, vcodec="libsvtav1")
    raw_c = fake_av.open("c.mp4", "w")
    assert isinstance(raw_c, _FakeContainer)

    # 4. Calling patch_depth_png_compress_level(None) restores original PIL save
    orig_save = getattr(Image.Image, "_ofw_orig_save", Image.Image.save)
    export.patch_depth_png_compress_level(1)
    assert Image.Image.save is not orig_save
    export.patch_depth_png_compress_level(None)
    assert Image.Image.save is orig_save


# =====================================================================
# 5. Streaming Parquet + PyAV verify() (full, sampled, fallback, and errors)
# =====================================================================


def _build_real_parquet_and_fake_video_dataset(
    dataset_dir: Path,
    chosen: list[tuple[Path, dict]],
    rgb_by_ep: list[dict[str, list[np.ndarray]]],
    depth_by_ep: list[dict[str, np.ndarray]],
    *,
    corrupt_video_ep: tuple[int, str, int] | None = None,
    truncate_video_key: str | None = None,
    corrupt_depth_ep: tuple[int, str, int] | None = None,
    corrupt_state_ep: int | None = None,
    eps_per_parquet: int = 2,
):
    """Write real LeRobot v3 Parquet files (with depth PNGs & tactile) + fake MP4 frame bank for PyAV streaming."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    fps = int(chosen[0][1]["fps"])
    cam_map = export.camera_map(chosen[0][1]["cameras"])
    depth_cams = chosen[0][1].get("depth", {}).get("cameras") or []
    depth_map = export.camera_map(depth_cams) if depth_cams else {}
    has_tactile = bool(chosen[0][1].get("tactile"))

    metas = []
    # Map mp4_path -> list of RGB uint8 frames
    mp4_frame_bank: dict[str, list[np.ndarray]] = {}
    video_time_cursor = {lr_key: 0 for lr_key in cam_map}
    global_row = 0

    # Create dummy mp4 files on disk so Path.is_file() checks pass
    video_tmpl = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    data_tmpl = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"

    parquet_buckets: dict[int, list[dict]] = {}

    for ep_idx, (h5_path, q) in enumerate(chosen):
        n = int(q["frames"])
        file_idx = ep_idx // eps_per_parquet
        start = global_row
        end = start + n
        meta = {
            "dataset_from_index": start,
            "dataset_to_index": end,
            "tasks": [q["instruction"]],
            "data/chunk_index": 0,
            "data/file_index": file_idx,
        }
        for lr_key, raw_cam in cam_map.items():
            vrel = video_tmpl.format(video_key=f"observation.images.{lr_key}", chunk_index=0, file_index=0)
            vpath = dataset_dir / vrel
            vpath.parent.mkdir(parents=True, exist_ok=True)
            vpath.write_bytes(b"fake-mp4")
            from_frame = video_time_cursor[lr_key]
            meta[f"videos/observation.images.{lr_key}/chunk_index"] = 0
            meta[f"videos/observation.images.{lr_key}/file_index"] = 0
            meta[f"videos/observation.images.{lr_key}/from_timestamp"] = from_frame / fps
            meta[f"videos/observation.images.{lr_key}/to_timestamp"] = (from_frame + n) / fps
            frames_list = [arr.copy() for arr in rgb_by_ep[ep_idx][raw_cam]]
            if corrupt_video_ep is not None and corrupt_video_ep == (ep_idx, lr_key, 0):
                frames_list[0][0:16, 0:16, :] = np.clip(frames_list[0][0:16, 0:16, :].astype(int) - 120, 0, 255).astype(
                    np.uint8
                )
            elif corrupt_video_ep is not None and corrupt_video_ep[0] == ep_idx and corrupt_video_ep[1] == lr_key:
                fidx = corrupt_video_ep[2]
                frames_list[fidx][0:16, 0:16, :] = np.where(frames_list[fidx][0:16, 0:16, :] > 128, 0, 255).astype(
                    np.uint8
                )
            mp4_frame_bank.setdefault(str(vpath), []).extend(frames_list)
            video_time_cursor[lr_key] += n

        with h5py.File(h5_path, "r") as f:
            state = np.concatenate([f[f"state/{k}s"][()] for k in q["state_keys"]], axis=1).astype(np.float32)
            action = np.concatenate([f[f"action/{k}s"][()] for k in q["state_keys"]], axis=1).astype(np.float32)
            if corrupt_state_ep == ep_idx:
                state[0, 0] += 5.0
            tac_fw = f[f"{export.TACTILE_PHYSX_GROUP}/force_world_n"][()] if has_tactile else None
            tac_tu = f[f"{export.TACTILE_TACMAP_GROUP}/depth_uint8"][()] if has_tactile else None

        bucket = parquet_buckets.setdefault(file_idx, [])
        for rel in range(n):
            row = {
                "index": start + rel,
                "episode_index": ep_idx,
                "frame_index": rel,
                "observation.state": state[rel].tolist(),
                "action": action[rel].tolist(),
            }
            for lr_cam, raw_cam in depth_map.items():
                d_frame = depth_by_ep[ep_idx][raw_cam][rel].copy()
                if corrupt_depth_ep == (ep_idx, lr_cam, rel):
                    d_frame[0, 0] = np.uint16((int(d_frame[0, 0]) + 5) % 65536)
                row[f"{export.DEPTH_FEATURE_PREFIX}{lr_cam}"] = {
                    "bytes": _encode_depth_png(d_frame, compress_level=1),
                    "path": f"depth_{ep_idx}_{rel}.png",
                }
            if has_tactile:
                row["observation.tactile.physx_elastomer_force_n"] = tac_fw[rel].tolist()
                row["observation.tactile.official_tacmap_depth_uint8"] = tac_tu[rel].tolist()
            bucket.append(row)
        metas.append(meta)
        global_row = end

    if truncate_video_key is not None:
        vrel = video_tmpl.format(video_key=f"observation.images.{truncate_video_key}", chunk_index=0, file_index=0)
        vkey = str(dataset_dir / vrel)
        mp4_frame_bank[vkey] = mp4_frame_bank[vkey][:-2]

    # Write real Parquet files with exact Arrow types
    for file_idx, rows in parquet_buckets.items():
        ppath = dataset_dir / data_tmpl.format(chunk_index=0, file_index=file_idx)
        ppath.parent.mkdir(parents=True, exist_ok=True)
        cols = {
            "index": pa.array([r["index"] for r in rows], type=pa.int64()),
            "episode_index": pa.array([r["episode_index"] for r in rows], type=pa.int64()),
            "frame_index": pa.array([r["frame_index"] for r in rows], type=pa.int64()),
            "observation.state": pa.array([r["observation.state"] for r in rows], type=pa.list_(pa.float32())),
            "action": pa.array([r["action"] for r in rows], type=pa.list_(pa.float32())),
        }
        img_struct_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        for lr_cam in depth_map:
            col_name = f"{export.DEPTH_FEATURE_PREFIX}{lr_cam}"
            cols[col_name] = pa.array([r[col_name] for r in rows], type=img_struct_type)
        if has_tactile:
            cols["observation.tactile.physx_elastomer_force_n"] = pa.array(
                [r["observation.tactile.physx_elastomer_force_n"] for r in rows],
                type=pa.list_(pa.list_(pa.float32())),
            )
            cols["observation.tactile.official_tacmap_depth_uint8"] = pa.array(
                [r["observation.tactile.official_tacmap_depth_uint8"] for r in rows],
                type=pa.list_(pa.list_(pa.list_(pa.uint8()))),
            )
        pq.write_table(pa.table(cols), ppath)

    open_counts: dict[str, int] = {}
    seek_counts: dict[str, int] = {}

    class _FakeFrame:
        def __init__(self, idx, rgb):
            self.pts = idx
            self.dts = idx
            self._rgb = rgb

        def to_ndarray(self, format="rgb24"):
            assert format == "rgb24"
            return self._rgb

    class _FakeContainer:
        def __init__(self, path_str):
            self._path = path_str
            self._frames = mp4_frame_bank[path_str]
            self._pos = 0
            stream = SimpleNamespace(time_base=1.0 / fps, thread_count=0)
            self.streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def seek(self, pts, stream=None, backward=True):
            seek_counts[self._path] = seek_counts.get(self._path, 0) + 1
            # Snap to even keyframe <= pts (simulating g=2)
            idx = max(0, min(int(pts), len(self._frames) - 1))
            if backward:
                idx = (idx // 2) * 2
            self._pos = idx

        def decode(self, stream):
            while self._pos < len(self._frames):
                i = self._pos
                self._pos += 1
                yield _FakeFrame(i, self._frames[i])

    fake_av = ModuleType("av")

    def _fake_av_open(path_str, mode="r"):
        open_counts[str(path_str)] = open_counts.get(str(path_str), 0) + 1
        return _FakeContainer(str(path_str))

    fake_av.open = _fake_av_open

    getitem_calls = {"count": 0}
    features = {
        "observation.state": {"dtype": "float32", "shape": (16,)},
        "action": {"dtype": "float32", "shape": (16,)},
    }
    for lr_key in cam_map:
        features[f"observation.images.{lr_key}"] = {"dtype": "video", "shape": (3, 32, 32)}
    for lr_cam in depth_map:
        features[f"{export.DEPTH_FEATURE_PREFIX}{lr_cam}"] = {"dtype": "image", "shape": (1, 32, 32)}

    class _StubDS:
        def __init__(self, _name, root):
            self.num_episodes = len(chosen)
            self.num_frames = global_row
            self.fps = fps
            self.features = features
            self.meta = SimpleNamespace(episodes=metas, video_path=video_tmpl, data_path=data_tmpl)

        def __getitem__(self, row_idx):
            getitem_calls["count"] += 1
            raise AssertionError("Streaming verify should NOT call LeRobotDataset.__getitem__")

    return _StubDS, fake_av, open_counts, seek_counts, getitem_calls


def _fake_modules_for_verify(ds_cls, fake_av=None):
    lr_pkg = ModuleType("lerobot")
    lr_ds_pkg = ModuleType("lerobot.datasets")
    lr_ds_mod = ModuleType("lerobot.datasets.lerobot_dataset")
    lr_ds_mod.LeRobotDataset = ds_cls
    xp_pkg = ModuleType("XPolicyLab")
    xp_utils = ModuleType("XPolicyLab.utils")
    xp_proc = ModuleType("XPolicyLab.utils.process_data")
    xp_proc.decode_image_bit = lambda buf: np.asarray(
        Image.open(io.BytesIO(bytes(buf).rstrip(b"\x00"))), dtype=np.uint8
    )
    mods = {
        "lerobot": lr_pkg,
        "lerobot.datasets": lr_ds_pkg,
        "lerobot.datasets.lerobot_dataset": lr_ds_mod,
        "XPolicyLab": xp_pkg,
        "XPolicyLab.utils": xp_utils,
        "XPolicyLab.utils.process_data": xp_proc,
    }
    if fake_av is not None:
        mods["av"] = fake_av
    return mods


def test_streaming_verify_full_sampled_and_error_gates(tmp_path: Path):
    chosen = []
    rgb_by_ep = []
    depth_by_ep = []
    for i in range(6):
        p = tmp_path / f"ep_{i:03d}.hdf5"
        env_cfg = "g1d_office" if i < 3 else "g1d_lab"
        q, rgbs, depths = _write_test_episode(
            p, ep_seed=i + 1, frames=10, env_cfg=env_cfg, include_depth=True, include_tactile=True
        )
        chosen.append((p, q))
        rgb_by_ep.append(rgbs)
        depth_by_ep.append(depths)

    ds_dir = tmp_path / "ds_ok"
    ds_cls, fake_av, open_counts, _, getitem_calls = _build_real_parquet_and_fake_video_dataset(
        ds_dir, chosen, rgb_by_ep, depth_by_ep
    )

    with patch.dict(sys.modules, _fake_modules_for_verify(ds_cls, fake_av)):
        # Full streaming verification (workers=1 in-process so fake modules are visible)
        ver = export.verify(ds_dir, "demo", chosen, require_depth=True, workers=1, stream_video=True)
        assert set(ver.keys()) == {
            "status",
            "episodes",
            "frames",
            "fps",
            "max_block_diff",
            "depth_cameras",
            "depth_encoding",
        }
        assert ver["status"] == "verified"
        assert (ver["episodes"], ver["frames"], ver["fps"]) == (6, 60, 30)
        assert ver["max_block_diff"] < 1.0
        assert ver["depth_cameras"] == ["cam_high", "cam_left_wrist"]
        assert ver["depth_encoding"] == "png_uint16_mm"
        assert getitem_calls["count"] == 0
        # Each camera's MP4 file must be opened ONCE across all 6 episodes (not 6 * 5 = 30 times!)
        assert list(open_counts.values()) == [1, 1]

        # Sampled verification checks subset for frames, includes metadata keys
        open_counts.clear()
        ver_s = export.verify(
            ds_dir, "demo", chosen, require_depth=True, workers=1, verify_sample=3, verify_frames=2, stream_video=True
        )
        assert ver_s["status"] == "verified"
        assert ver_s["verify_mode"] == "sampled"
        assert ver_s["verified_episodes"] == 3
        assert list(open_counts.values()) == [1, 1]

        # Sampled verification STILL checks metadata on ALL episodes (even unsampled episode 2)
        bad_chosen = list(chosen)
        bad_q = dict(bad_chosen[2][1], instruction="wrong instruction")
        bad_chosen[2] = (bad_chosen[2][0], bad_q)
        with pytest.raises(ValueError, match="Episode 2.*length or instruction differs"):
            export.verify(ds_dir, "demo", bad_chosen, require_depth=True, workers=1, verify_sample=2)

    # Corrupt 16x16 block in video must fail
    ds_bad_vid = tmp_path / "ds_bad_vid"
    ds_cls_bv, fake_av_bv, _, _, _ = _build_real_parquet_and_fake_video_dataset(
        ds_bad_vid, chosen, rgb_by_ep, depth_by_ep, corrupt_video_ep=(3, "cam_left_wrist", 9)
    )
    with patch.dict(sys.modules, _fake_modules_for_verify(ds_cls_bv, fake_av_bv)):
        with pytest.raises(ValueError, match="Episode 3.*cam_left_wrist frame 9: 16x16 block diff"):
            export.verify(ds_bad_vid, "demo", chosen, require_depth=True, workers=1, stream_video=True)

    # Truncated video must fail
    ds_trunc = tmp_path / "ds_trunc"
    ds_cls_tr, fake_av_tr, _, _, _ = _build_real_parquet_and_fake_video_dataset(
        ds_trunc, chosen, rgb_by_ep, depth_by_ep, truncate_video_key="cam_high"
    )
    with patch.dict(sys.modules, _fake_modules_for_verify(ds_cls_tr, fake_av_tr)):
        with pytest.raises(ValueError, match="could not decode frame near timestamp"):
            export.verify(ds_trunc, "demo", chosen, require_depth=True, workers=1, stream_video=True)

    # 16-bit depth mismatch in Parquet PNG must fail
    ds_bad_depth = tmp_path / "ds_bad_depth"
    ds_cls_bd, fake_av_bd, _, _, _ = _build_real_parquet_and_fake_video_dataset(
        ds_bad_depth, chosen, rgb_by_ep, depth_by_ep, corrupt_depth_ep=(4, "cam_high", 0)
    )
    with patch.dict(sys.modules, _fake_modules_for_verify(ds_cls_bd, fake_av_bd)):
        with pytest.raises(ValueError, match="Episode 4.*observation.depth.cam_high frame 0: lossless uint16 depth"):
            export.verify(ds_bad_depth, "demo", chosen, require_depth=True, workers=1, stream_video=True)

    # Corrupted state in Parquet must fail
    ds_bad_state = tmp_path / "ds_bad_state"
    ds_cls_bs, fake_av_bs, _, _, _ = _build_real_parquet_and_fake_video_dataset(
        ds_bad_state, chosen, rgb_by_ep, depth_by_ep, corrupt_state_ep=1
    )
    with patch.dict(sys.modules, _fake_modules_for_verify(ds_cls_bs, fake_av_bs)):
        with pytest.raises(AssertionError):
            export.verify(ds_bad_state, "demo", chosen, require_depth=True, workers=1, stream_video=True)


def test_stream_decode_video_frames_seek_jump_duplicate_and_overshoot_recovery():
    fps = 30
    total_frames = 300
    frames = [np.full((8, 8, 3), i % 250, dtype=np.uint8) for i in range(total_frames)]
    seeks = []
    overshoot_once = {"triggered": False}

    class _Frm:
        def __init__(self, idx):
            self.pts = idx
            self.dts = idx

        def to_ndarray(self, format="rgb24"):
            return frames[self.pts]

    class _Container:
        def __init__(self):
            self.pos = 0
            self.streams = SimpleNamespace(video=[SimpleNamespace(time_base=1.0 / fps, thread_count=0)])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def seek(self, pts, stream=None, backward=True):
            seeks.append(pts)
            # Deliberately overshoot on the first non-zero seek to test fallback recovery
            if pts > 0 and not overshoot_once["triggered"]:
                overshoot_once["triggered"] = True
                self.pos = min(total_frames - 1, pts + 10)
            else:
                self.pos = max(0, (int(pts) // 2) * 2)

        def decode(self, stream):
            while self.pos < total_frames:
                i = self.pos
                self.pos += 1
                yield _Frm(i)

    fake_av = ModuleType("av")
    fake_av.open = lambda path: _Container()

    with patch.dict(sys.modules, {"av": fake_av}):
        targets = [
            ("f250", 250 / fps),
            ("f0", 0 / fps),
            ("f0_dup", 0 / fps),
            ("f5", 5 / fps),
            ("f150", 150 / fps),
        ]
        decoded = export._stream_decode_video_frames("dummy.mp4", targets, fps=fps, thread_count=1)
        assert np.array_equal(decoded["f0"], frames[0])
        assert np.array_equal(decoded["f0_dup"], frames[0])
        assert np.array_equal(decoded["f5"], frames[5])
        assert np.array_equal(decoded["f150"], frames[150])
        assert np.array_equal(decoded["f250"], frames[250])
        assert len(seeks) >= 2  # jumped to 150 (with overshoot recovery) and jumped to 250


def test_select_verify_episodes_stratified_and_frame_picks():
    chosen = [(Path(f"ep_{i}.hdf5"), {"env_cfg": "env_a" if i < 5 else "env_b"}) for i in range(10)]
    assert export._select_verify_episodes(chosen, None) == list(range(10))
    assert export._select_verify_episodes(chosen, 0) == list(range(10))
    assert export._select_verify_episodes(chosen, 20) == list(range(10))
    sample = export._select_verify_episodes(chosen, 4)
    assert len(sample) == 4
    assert 0 in sample and 9 in sample
    assert any(i < 5 for i in sample) and any(i >= 5 for i in sample)

    assert export._verify_frame_picks(100, 5) == [0, 25, 50, 74, 99]
    assert export._verify_frame_picks(100, 2) == [0, 99]
    assert export._verify_frame_picks(100, 1) == [0]
    assert export._verify_frame_picks(4, 5) == [0, 1, 2, 3]


# =====================================================================
# 6. NVMe Scratch Staging & Unit-Level Pre-Sharding (merge_shards)
# =====================================================================


def test_publish_from_scratch_same_fs_and_cross_fs_fallback(tmp_path: Path):
    src1 = tmp_path / "scratch" / "ds1"
    src1.mkdir(parents=True)
    (src1 / "hello.txt").write_text("ok")
    dst1 = tmp_path / "out" / "ds1"
    export._publish_from_scratch(src1, dst1)
    assert (dst1 / "hello.txt").read_text() == "ok"
    assert not src1.exists()

    # Existing destination must raise FileExistsError
    src_dup = tmp_path / "scratch" / "ds_dup"
    src_dup.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        export._publish_from_scratch(src_dup, dst1)

    # Simulate EXDEV on first rename so cross-FS copytree + atomic rename path is exercised
    src2 = tmp_path / "scratch" / "ds2"
    src2.mkdir(parents=True)
    (src2 / "data.bin").write_bytes(b"12345")
    dst2 = tmp_path / "out" / "ds2"
    real_rename = os.rename
    calls = {"n": 0}

    def fake_rename(a, b):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(18, "Invalid cross-device link")
        return real_rename(a, b)

    with patch.object(os, "rename", side_effect=fake_rename):
        export._publish_from_scratch(src2, dst2)
    assert (dst2 / "data.bin").read_bytes() == b"12345"
    assert not src2.exists()
    assert not list(dst2.parent.glob(".ds2.tmp.*"))


def test_merge_shards_end_to_end_and_consistency_guards(tmp_path: Path):
    # Create 2 pre-exported shards with 2 episodes each
    shard_dirs = []
    all_chosen = []
    all_rgb = []
    all_depth = []
    for s_idx in range(2):
        s_dir = tmp_path / "shards" / f"unit_{s_idx:03d}"
        s_dir.mkdir(parents=True)
        prov = []
        for k in range(2):
            ep_id = s_idx * 2 + k
            h5 = tmp_path / "raw" / f"ep_{ep_id:03d}.hdf5"
            h5.parent.mkdir(parents=True, exist_ok=True)
            q, rgbs, depths = _write_test_episode(h5, ep_seed=ep_id + 10, frames=6, include_depth=True)
            all_chosen.append((h5, q))
            all_rgb.append(rgbs)
            all_depth.append(depths)
            prov.append(dict(raw=str(h5.resolve()), **q))
        (s_dir / "collection_config.json").write_text(json.dumps({"revision": {"commit": "deadbeef", "dirty": False}}))
        (s_dir / "collection_quality.json").write_text(json.dumps(prov))
        (s_dir / "export_verification.json").write_text(json.dumps({"status": "verified"}))
        shard_dirs.append(s_dir)

    aggr_calls = []

    def fake_aggregate(repo_ids, aggr_repo_id, roots, aggr_root):
        aggr_calls.append((list(repo_ids), aggr_repo_id, list(roots), Path(aggr_root)))
        # Populate aggr_root with real parquet + fake mp4 dataset
        _build_real_parquet_and_fake_video_dataset(Path(aggr_root), all_chosen, all_rgb, all_depth)

    # Build matching stub DS & fake_av bound to the scratch build path
    scratch_dir = tmp_path / "nvme_scratch"
    out_dir = tmp_path / "final_out"
    expected_build_dir = scratch_dir / "merged_demo"
    ds_cls, fake_av, _, _, _ = _build_real_parquet_and_fake_video_dataset(
        expected_build_dir, all_chosen, all_rgb, all_depth
    )
    # Remove pre-built dir so merge_shards creates it cleanly via fake_aggregate
    import shutil

    shutil.rmtree(expected_build_dir)

    lr_aggr_mod = ModuleType("lerobot.datasets.aggregate")
    lr_aggr_mod.aggregate_datasets = fake_aggregate
    mods = _fake_modules_for_verify(ds_cls, fake_av)
    mods["lerobot.datasets.aggregate"] = lr_aggr_mod

    with patch.dict(sys.modules, mods):
        ver = export.merge_shards(
            shard_dirs,
            "merged_demo",
            out_dir,
            require_depth=True,
            workers=1,
            scratch=scratch_dir,
        )
    assert ver["status"] == "verified"
    assert ver["episodes"] == 4
    assert ver["frames"] == 24
    assert len(aggr_calls) == 1
    assert aggr_calls[0][0] == ["unit_000", "unit_001"]
    final_ds = out_dir / "merged_demo"
    assert (final_ds / "README.md").is_file()
    assert json.loads((final_ds / "export_verification.json").read_text())["status"] == "verified"
    assert len(json.loads((final_ds / "collection_quality.json").read_text())) == 4
    assert not expected_build_dir.exists()  # moved cleanly out of scratch

    # skip_verify writes status="skipped" (blocked by audit.py)
    out_skip = tmp_path / "final_skip"
    with patch.dict(sys.modules, mods):
        ver_skip = export.merge_shards(shard_dirs, "merged_skip", out_skip, require_depth=True, skip_verify=True)
    assert ver_skip["status"] == "skipped"
    assert ver_skip["all_shards_verified"] is True
    assert ver_skip["shards_merged"] == 2

    # Duplicate layout across shards must fail
    with pytest.raises(ValueError, match="Duplicate layout across merged shards"):
        export.merge_shards([shard_dirs[0], shard_dirs[0]], "dup_ds", tmp_path / "out_dup")

    # Different code revisions must fail
    bad_rev_dir = tmp_path / "shards" / "unit_bad_rev"
    shutil.copytree(shard_dirs[1], bad_rev_dir)
    (bad_rev_dir / "collection_config.json").write_text(json.dumps({"revision": {"commit": "cafebabe", "dirty": True}}))
    with pytest.raises(ValueError, match="different code revisions"):
        export.merge_shards([shard_dirs[0], bad_rev_dir], "bad_rev_ds", tmp_path / "out_rev")


def test_parallel_parquet_verify_workers_and_stream_fallback(tmp_path: Path):
    """Exercise real spawned ProcessPoolExecutor workers on real multi-file Parquet + depth PNGs."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    chosen = []
    rgb_by_ep = []
    depth_by_ep = []
    for i in range(8):
        p = tmp_path / f"ep_{i:03d}.hdf5"
        q, rgbs, depths = _write_test_episode(p, ep_seed=50 + i, frames=6, include_depth=True, include_tactile=True)
        chosen.append((p, q))
        rgb_by_ep.append(rgbs)
        depth_by_ep.append(depths)

    ds_dir = tmp_path / "ds_multi_pq"
    ds_cls, fake_av, _, _, getitem_calls = _build_real_parquet_and_fake_video_dataset(
        ds_dir, chosen, rgb_by_ep, depth_by_ep, eps_per_parquet=2
    )
    ds = ds_cls("demo", ds_dir)
    depth_map = export.camera_map(chosen[0][1]["depth"]["cameras"])
    with patch.dict(sys.modules, {"av": fake_av}):
        plan = export._plan_streaming_verify(
            ds_dir, ds, chosen, list(range(len(chosen))), ds.meta.episodes, depth_map, 5
        )
    assert plan is not None
    parquet_jobs, _ = plan
    assert len(parquet_jobs) == 4  # 8 episodes / 2 per parquet file

    # Execute real _verify_parquet_file_job across spawned worker processes (proves picklability & real parallelism)
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=spawn) as pool:
        list(pool.map(export._verify_parquet_file_job, parquet_jobs))

    # Also verify stream_video=False falls back cleanly to LeRobotDataset.__getitem__
    with patch.dict(sys.modules, _fake_modules_for_verify(ds_cls, fake_av)):
        with pytest.raises(AssertionError, match="Streaming verify should NOT call"):
            export.verify(ds_dir, "demo", chosen, require_depth=True, workers=1, stream_video=False)
        assert getitem_calls["count"] == 1


def test_cli_flag_validation_and_scratch_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OFW_EXPORT_SCRATCH", str(tmp_path / "nvme"))
    assert export._resolve_scratch_dir(None) == (tmp_path / "nvme").resolve()
    assert export._resolve_scratch_dir(tmp_path / "cli_nvme") == (tmp_path / "cli_nvme").resolve()

    bad_argvs = [
        ["export.py", "--run", str(tmp_path), "--episodes", "1", "--name", "d", "--shards", "0"],
        ["export.py", "--run", str(tmp_path), "--episodes", "1", "--name", "d", "--av1-threads", "-1"],
        ["export.py", "--run", str(tmp_path), "--episodes", "1", "--name", "d", "--depth-png-compress-level", "10"],
        ["export.py", "--run", str(tmp_path), "--episodes", "1", "--name", "d", "--verify-frames", "0"],
        ["export.py", "--run", str(tmp_path), "--merge-shard", str(tmp_path), "--name", "d", "--output", str(tmp_path)],
        ["export.py", "--merge-shard", str(tmp_path), "--name", "d"],
    ]
    for argv in bad_argvs:
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
            export.main()
        assert exc.value.code == 2


def test_selective_load_vision_merge_and_1d_state_pick_refs(tmp_path: Path):
    h5 = tmp_path / "mixed.hdf5"
    with h5py.File(h5, "w") as f:
        f.create_dataset("vision/cam_head/colors", data=np.zeros((3, 8, 8, 3), dtype=np.uint8))
        f.create_dataset("vision/cam_aux/rgb", data=np.ones((3, 8, 8, 3), dtype=np.uint8))
        f.create_dataset("state/left_arm_joint_states", data=np.zeros((3, 7), dtype=np.float32))
        f.create_dataset("state/lift_joint_states", data=np.array([0.1, 0.2, 0.3], dtype=np.float32))
        f.create_dataset("action/left_arm_joint_states", data=np.zeros((3, 7), dtype=np.float32))
        f.create_dataset("action/lift_joint_states", data=np.array([0.1, 0.2, 0.3], dtype=np.float32))

    # Both standard vision/<cam>/colors and custom vision/<cam>/rgb must coexist without clobbering
    loaded = export.load_hdf5_selective(
        h5,
        camera_candidates={"aux": [("vision", "cam_aux", "rgb")], "head": [("vision", "cam_head", "colors")]},
        decode_images=False,
    )
    assert set(loaded["vision"].keys()) == {"cam_aux", "cam_head"}

    # 1D HDF5 state/action dataset (T,) must reshape to (T, 1) cleanly in _read_hdf5_pick_refs
    refs = export._read_hdf5_pick_refs(
        h5,
        {"state_keys": ["left_arm_joint_state", "lift_joint_state"]},
        [0, 2],
        include_tactile=False,
    )
    assert refs["state"].shape == (2, 8)
    assert refs["action"].shape == (2, 8)
    np.testing.assert_allclose(refs["state"][:, 7], [0.1, 0.3], atol=1e-6)


def test_stream_decode_none_time_base_and_long_gop_no_quadratic_reseek():
    fps = 30
    total_frames = 300
    frames = [np.full((8, 8, 3), i % 250, dtype=np.uint8) for i in range(total_frames)]

    # 1. stream.time_base=None must fall back cleanly to frame-index stepping without TypeError
    class _NoTBContainer:
        def __init__(self):
            self.stream = SimpleNamespace(time_base=None, thread_count=0, thread_type=None)
            self.streams = SimpleNamespace(video=[self.stream])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def decode(self, stream):
            for i in range(10):
                yield SimpleNamespace(pts=None, dts=None, to_ndarray=lambda format="rgb24", _i=i: frames[_i])

    c_notb = _NoTBContainer()
    fake_av_notb = ModuleType("av")
    fake_av_notb.open = lambda p: c_notb
    with patch.dict(sys.modules, {"av": fake_av_notb}):
        out = export._stream_decode_video_frames("notb.mp4", [("a", 0.0), ("b", 5 / fps)], fps=fps, thread_count=2)
    assert np.array_equal(out["a"], frames[0])
    assert np.array_equal(out["b"], frames[5])
    assert c_notb.stream.thread_type == "AUTO"
    assert c_notb.stream.thread_count == 2

    # 2. Long-GOP video (single keyframe at 0) must disable seeking after first no-op seek -> <= total_frames decoded
    seeks = []
    decoded_count = {"n": 0}

    class _LongGOPContainer:
        def __init__(self):
            self.pos = 0
            self.streams = SimpleNamespace(video=[SimpleNamespace(time_base=1.0 / fps, thread_count=0)])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def seek(self, pts, stream=None, backward=True):
            seeks.append(pts)
            self.pos = 0  # simulates GOP with keyframe only at 0

        def decode(self, stream):
            while self.pos < total_frames:
                i = self.pos
                self.pos += 1
                decoded_count["n"] += 1
                yield SimpleNamespace(pts=i, dts=i, to_ndarray=lambda format="rgb24", _i=i: frames[_i])

    fake_av_lg = ModuleType("av")
    fake_av_lg.open = lambda p: _LongGOPContainer()
    with patch.dict(sys.modules, {"av": fake_av_lg}):
        targets = [(f"t{i}", (i * 60) / fps) for i in range(5)]  # frames 0, 60, 120, 180, 240
        out_lg = export._stream_decode_video_frames("long_gop.mp4", targets, fps=fps, thread_count=1)
    for i in range(5):
        assert np.array_equal(out_lg[f"t{i}"], frames[i * 60])
    assert len(seeks) == 1  # tried once, saw keyframe didn't advance past prev_pts, switched to sequential
    assert decoded_count["n"] <= 245


def test_parquet_row_group_pruning_and_split_video_jobs_and_dup_merge_basenames(tmp_path: Path):
    # 1. Verify Parquet row-group pruning skips untouched row groups
    ppath = tmp_path / "multi_rg.parquet"
    writer = pq.ParquetWriter(
        ppath,
        pa.schema([("index", pa.int64()), ("v", pa.int64())]),
    )
    for rg in range(5):
        base = rg * 10
        writer.write_table(
            pa.table(
                {
                    "index": pa.array(list(range(base, base + 10)), type=pa.int64()),
                    "v": pa.array([rg] * 10, type=pa.int64()),
                }
            )
        )
    writer.close()
    pf = pq.ParquetFile(ppath)
    assert pf.num_row_groups == 5
    assert export._select_parquet_row_groups(pf, {0, 4, 49}) == [0, 4]
    assert export._select_parquet_row_groups(pf, {25}) == [2]
    assert export._select_parquet_row_groups(pf, {999}) == []

    # 2. _split_video_jobs splits large multi-episode single-MP4 jobs when workers > video_files, no-op for workers=1
    dummy_specs = [(i, tmp_path / f"e{i}.h5", [0, 5], float(i)) for i in range(48)]
    raw_jobs = [("cam_high", "cam_head", tmp_path / "v0.mp4", 30, dummy_specs)]
    assert len(export._split_video_jobs(raw_jobs, desired_workers=1)) == 1
    split3 = export._split_video_jobs(raw_jobs, desired_workers=3)
    assert len(split3) == 3
    assert sum(len(j[4]) for j in split3) == 48

    # 3. merge_shards disambiguates identical shard directory basenames (e.g. unit_0/demo, unit_1/demo)
    shard_dirs = []
    for s_idx in range(2):
        s_dir = tmp_path / f"unit_{s_idx}" / "same_name"
        s_dir.mkdir(parents=True)
        h5 = tmp_path / f"raw_{s_idx}.hdf5"
        q, _, _ = _write_test_episode(h5, ep_seed=200 + s_idx, frames=4, include_depth=True)
        (s_dir / "collection_config.json").write_text(json.dumps({"revision": {"commit": "abc", "dirty": False}}))
        (s_dir / "collection_quality.json").write_text(json.dumps([dict(raw=str(h5.resolve()), **q)]))
        (s_dir / "export_verification.json").write_text(json.dumps({"status": "verified"}))
        shard_dirs.append(s_dir)

    seen_repo_ids = []

    def _capture_aggr(repo_ids, aggr_repo_id, roots, aggr_root):
        seen_repo_ids.extend(repo_ids)
        Path(aggr_root).mkdir(parents=True, exist_ok=True)

    lr_aggr = ModuleType("lerobot.datasets.aggregate")
    lr_aggr.aggregate_datasets = _capture_aggr
    fake_mods = {
        "lerobot": ModuleType("lerobot"),
        "lerobot.datasets": ModuleType("lerobot.datasets"),
        "lerobot.datasets.aggregate": lr_aggr,
    }
    with patch.dict(sys.modules, fake_mods):
        export.merge_shards(shard_dirs, "merged_same", tmp_path / "out_same", require_depth=True, skip_verify=True)
    assert seen_repo_ids == ["same_name_shard000", "same_name_shard001"]

    # 4. Null video pointer in meta/episodes raises clear ValueError instead of TypeError
    bad_h5 = tmp_path / "ep_null.hdf5"
    bad_q, _, _ = _write_test_episode(bad_h5, ep_seed=300, frames=4, include_depth=False)
    ds_null = tmp_path / "ds_null"
    (ds_null / "data").mkdir(parents=True)
    pq.write_table(pa.table({"index": pa.array([0], type=pa.int64())}), ds_null / "data" / "f.parquet")
    bad_meta = {
        "dataset_from_index": 0,
        "dataset_to_index": 4,
        "tasks": [bad_q["instruction"]],
        "videos/observation.images.cam_high/chunk_index": None,
        "videos/observation.images.cam_high/file_index": 0,
        "videos/observation.images.cam_high/from_timestamp": 0.0,
    }
    stub_ds = SimpleNamespace(
        fps=30,
        meta=SimpleNamespace(
            video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            data_path=None,
        ),
    )
    with patch.dict(sys.modules, {"av": ModuleType("av")}):
        with pytest.raises(ValueError, match="null video pointer in meta/episodes"):
            export._plan_streaming_verify(ds_null, stub_ds, [(bad_h5, bad_q)], [0], [bad_meta], {}, 5)


def test_resolve_staging_root_readonly_root_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When ROOT is read-only (e.g. /shared/opt/ofw-datagen-cli/current), staging automatically falls back
    to a writable directory instead of failing with PermissionError on ROOT/data."""
    ro_root = tmp_path / "ro_cli_root"
    ro_root.mkdir()
    out_dir = tmp_path / "out_lerobot"
    out_dir.mkdir()
    ro_root.chmod(0o555)
    try:
        # 1. Read-only ROOT without scratch -> falls back to <output>/.staging_<name> (or /scratch/tmp/$USER)
        staging_root, ephemeral = export._resolve_staging_root("demo_ds", out_dir, root=ro_root)
        assert ephemeral is True
        assert staging_root != ro_root / "data"
        # Must be actually creatable/writable
        staging_root.mkdir(parents=True, exist_ok=True)
        (staging_root / "probe.txt").write_text("ok")
        assert (staging_root / "probe.txt").is_file()

        # 2. Explicit --staging-dir wins and is non-ephemeral
        custom_stage = tmp_path / "custom_stage"
        sr2, eph2 = export._resolve_staging_root("demo_ds", out_dir, staging_dir=custom_stage, root=ro_root)
        assert sr2 == custom_stage.resolve()
        assert eph2 is False

        # 3. Explicit --scratch places staging under <scratch>/_staging_<name>
        scratch_dir = tmp_path / "nvme_scratch"
        sr3, eph3 = export._resolve_staging_root("demo_ds", out_dir, scratch=scratch_dir, root=ro_root)
        assert sr3 == scratch_dir.resolve() / "_staging_demo_ds"
        assert eph3 is True

        # 4. Writable ROOT preserves legacy ROOT/data behavior
        rw_root = tmp_path / "rw_repo"
        rw_root.mkdir()
        sr4, eph4 = export._resolve_staging_root("demo_ds", out_dir, root=rw_root)
        assert sr4 == rw_root / "data"
        assert eph4 is False

        # 5. Read-only ROOT prefers OFW_JOB_DIR over retired /scratch/tmp/$USER
        job_dir = tmp_path / "job_nvme"
        job_dir.mkdir()
        monkeypatch.setenv("OFW_JOB_DIR", str(job_dir))
        sr5, eph5 = export._resolve_staging_root("demo_ds", out_dir, root=ro_root)
        assert eph5 is True
        assert sr5.parent == job_dir
    finally:
        ro_root.chmod(0o755)


def test_patch_converter_flushes_data_writer_and_avoids_add_frame_cycle(tmp_path: Path):
    """P0 regression: patch_converter flushes dataset.finalize() and avoids bound-method ref cycle on add_frame."""
    import weakref

    h5_path = tmp_path / "ep0.hdf5"
    with h5py.File(h5_path, "w") as f:
        d = f.create_dataset("vision/cam_head/depths", data=np.full((2, 4, 4), 1000, dtype=np.uint16))
        d.attrs["unit"] = "mm"

    class _FakeDataset:
        def __init__(self):
            self.frames = []
            self.finalized = 0

        def add_frame(self, frame):
            self.frames.append(frame)

        def finalize(self):
            self.finalized += 1

    orig_finalize_calls = []

    def _orig_convert_one(input_path, dataset, *args, **kwargs):
        dataset.add_frame({"step": 0})
        dataset.add_frame({"step": 1})

    conv = SimpleNamespace(
        CAMERA_CANDIDATES={},
        create_empty_dataset=lambda *a, **kw: None,
        convert_one=_orig_convert_one,
        finalize_dataset=lambda ds: orig_finalize_calls.append(ds),
    )
    export.patch_converter(conv, cameras=["cam_head"], depth_cameras=["cam_head"])

    ds = _FakeDataset()
    conv.convert_one(h5_path, ds, "RoboDojo", "v1.0", [8, 8], [8, 8], 4, 4)
    assert len(ds.frames) == 2
    assert "observation.depth.cam_high" in ds.frames[0]
    # Must NOT bind `dataset.add_frame` onto instance __dict__ (would create self-reference cycle blocking __del__)
    assert "add_frame" not in ds.__dict__

    conv.finalize_dataset(ds)
    assert len(orig_finalize_calls) == 1
    assert ds.finalized == 1

    ref = weakref.ref(ds)
    orig_finalize_calls.clear()
    del ds
    assert ref() is None


def test_check_vcodec_available_probes_encoder_open():
    """P2 regression: hardware codecs fail fast if av.CodecContext.create(vcodec, 'w').open() raises."""
    fake_av = ModuleType("av")
    fake_av.codec = SimpleNamespace(Codec=lambda name, mode: SimpleNamespace(name=name, mode=mode))

    class _FailCtx:
        def __init__(self):
            self.closed = False

        def open(self):
            raise RuntimeError("OpenEncodeSessionEx failed: unsupported device (2)")

        def close(self):
            self.closed = True

    ctx_holder = []

    class _CodecContext:
        @staticmethod
        def create(name, mode):
            c = _FailCtx()
            ctx_holder.append(c)
            return c

    fake_av.CodecContext = _CodecContext
    with patch.dict(sys.modules, {"av": fake_av}):
        with pytest.raises(RuntimeError, match="unsupported device"):
            export._check_vcodec_available("av1_nvenc")
    assert len(ctx_holder) == 1 and ctx_holder[0].closed


def test_check_raw_episodes_caps_obs_concurrency_at_8(monkeypatch: pytest.MonkeyPatch):
    """P2 regression: auto workers in check_raw_episodes cap at 8 under an object-store FUSE mount."""
    seen_max_auto = []

    def _capture_resolve(workers, count, *, threshold, max_auto):
        seen_max_auto.append(max_auto)
        return 1

    monkeypatch.setattr(export, "_resolve_workers", _capture_resolve)
    monkeypatch.setattr(export, "_check_one_raw_episode", lambda item: None)
    monkeypatch.setattr(export, "depth_cameras_from_chosen", lambda chosen, require_depth=False: [])

    obs_chosen = [(Path("/mnt/object_store/alice/raw/ep0.hdf5"), {"frames": 10})]
    export.check_raw_episodes(obs_chosen)
    assert seen_max_auto[-1] == 8

    nvme_chosen = [(Path("/scratch/jobs/123/raw/ep0.hdf5"), {"frames": 10})]
    export.check_raw_episodes(nvme_chosen)
    assert seen_max_auto[-1] == 16


def test_select_parquet_row_groups_with_struct_depth_columns(tmp_path: Path):
    """Regression for live Job 63176: struct depth columns shift Parquet leaf column indices vs Arrow field indices."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Put 2 struct<bytes, path> columns BEFORE `index` (just like LeRobot depth datasets) and write 3 row groups
    # with global indices 1700..1999 (none overlapping frame_index 0..99).
    p = tmp_path / "file-001.parquet"
    depth_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            ("observation.depth.cam_high", depth_struct),
            ("observation.depth.cam_high_right", depth_struct),
            ("frame_index", pa.int64()),
            ("episode_index", pa.int64()),
            ("index", pa.int64()),
        ]
    )
    with pq.ParquetWriter(p, schema) as w:
        for rg in range(3):
            base = 1700 + rg * 100
            n = 100
            tbl = pa.table(
                {
                    "observation.depth.cam_high": pa.array([{"bytes": b"x", "path": None}] * n, type=depth_struct),
                    "observation.depth.cam_high_right": pa.array(
                        [{"bytes": b"y", "path": None}] * n, type=depth_struct
                    ),
                    "frame_index": pa.array(list(range(n)), type=pa.int64()),
                    "episode_index": pa.array([10 + rg] * n, type=pa.int64()),
                    "index": pa.array(list(range(base, base + n)), type=pa.int64()),
                }
            )
            w.write_table(tbl)

    pf = pq.ParquetFile(p)
    assert pf.num_row_groups == 3
    # Arrow field index of "index" is 4, whereas Parquet leaf index is 6!
    assert pf.schema_arrow.get_field_index("index") == 4
    assert export._select_parquet_row_groups(pf, {1731}) == [0]
    assert export._select_parquet_row_groups(pf, {1850, 1999}) == [1, 2]


def test_patch_streaming_encoder_start_episode_preserves_thread_queue_refs():
    """Regression test matching lerobot 0.4.4 StreamingVideoEncoder.start_episode().

    Worker threads capture frame_queue and result_queue by reference during start_episode;
    patching must construct _BlockingPutQueue *before* spawning the thread, leave the
    maxsize=1 result_queue unwrapped, and never replace queues after thread start.
    """
    import queue as _q
    import threading as _th

    class _FakeCameraEncoderThread(_th.Thread):
        def __init__(self, frame_queue, result_queue):
            super().__init__(daemon=True)
            self.frame_queue = frame_queue
            self.result_queue = result_queue
            self.frames = []

        def run(self):
            while True:
                item = self.frame_queue.get(timeout=2.0)
                if item is None:
                    self.result_queue.put(("ok", len(self.frames)))
                    return
                self.frames.append(item)

    class _FakeStreamingVideoEncoder:
        def __init__(self, vcodec="libsvtav1", queue_maxsize=30):
            self.vcodec = vcodec
            self.queue_maxsize = queue_maxsize
            self._frame_queues = {}
            self._result_queues = {}
            self._threads = {}

        def start_episode(self, video_keys, temp_dir):
            for key in video_keys:
                fq = _q.Queue(maxsize=self.queue_maxsize)
                rq = _q.Queue(maxsize=1)
                t = _FakeCameraEncoderThread(fq, rq)
                t.start()
                self._frame_queues[key] = fq
                self._result_queues[key] = rq
                self._threads[key] = t

        def feed_frame(self, key, frame):
            self._frame_queues[key].put(frame, block=False, timeout=0.01)

        def finish_episode(self, key):
            self._frame_queues[key].put(None)
            self._threads[key].join(timeout=2.0)
            return self._result_queues[key].get(timeout=2.0)

    export.patch_streaming_encoder(_FakeStreamingVideoEncoder, av1_preset=8, queue_maxsize=16)
    try:
        enc = _FakeStreamingVideoEncoder(queue_maxsize=8)
        assert enc.queue_maxsize == 16
        enc.start_episode(["cam_high"], Path("/tmp"))
        fq = enc._frame_queues["cam_high"]
        rq = enc._result_queues["cam_high"]
        th = enc._threads["cam_high"]

        # Worker thread MUST share the exact same queue objects, and ONLY frame_queue is wrapped
        assert isinstance(fq, export._BlockingPutQueue)
        assert fq.maxsize == 16
        assert fq is th.frame_queue
        assert type(rq) is _q.Queue
        assert rq.maxsize == 1
        assert rq is th.result_queue

        for i in range(5):
            enc.feed_frame("cam_high", i)
        # feed_frame must not orphan the queue
        assert enc._frame_queues["cam_high"] is th.frame_queue
        assert enc.finish_episode("cam_high") == ("ok", 5)
    finally:
        export.restore_streaming_encoder(_FakeStreamingVideoEncoder)
    assert _q.Queue is export._ORIG_QUEUE_CLS


def test_native_lerobot_exporter_single_open_asymmetric_depth_and_legacy_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """M1-1A: BzfLeRobotExporter opens each HDF5 once, handles 16D/19D/asymmetric+depth, and leaves sys.argv intact."""
    import types

    import h5py

    from scripts.datagen import _lerobot_exporter as ne

    data_root = tmp_path / "data"
    env_cfg_root = tmp_path / "env_cfg"
    (env_cfg_root / "robot").mkdir(parents=True)
    (env_cfg_root / "g1d_test.yml").write_text("config:\n  robot: g1d\nobservation:\n  collect_freq: 30\n")
    (env_cfg_root / "robot" / "_robot_info.json").write_text(json.dumps({"g1d": {"arm_dim": [7, 7], "ee_dim": [1, 1]}}))

    ep_dir = data_root / "ds" / "pick" / "g1d_test" / "data"
    ep_dir.mkdir(parents=True)
    h5_path = ep_dir / "ep_000000.hdf5"
    T, H, W = 3, 16, 20
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("instruction", data="pick up cup")
        sg = f.create_group("state")
        ag = f.create_group("action")
        for grp in (sg, ag):
            grp.create_dataset("left_arm_joint_states", data=np.zeros((T, 7), dtype=np.float32))
            grp.create_dataset("left_ee_joint_states", data=np.zeros((T, 1), dtype=np.float32))
            grp.create_dataset("right_arm_joint_states", data=np.ones((T, 7), dtype=np.float32))
            grp.create_dataset("right_ee_joint_states", data=np.ones((T, 1), dtype=np.float32))
            grp.create_dataset("waist_joint_states", data=np.full((T, 2), 0.2, dtype=np.float32))
            grp.create_dataset("lift_joint_states", data=np.full((T, 1), 0.1, dtype=np.float32))
        sg.create_dataset("base_poses", data=np.full((T, 3), 0.5, dtype=np.float32))
        ag.create_dataset("base_velocitys", data=np.full((T, 2), 0.3, dtype=np.float32))
        cg = f.create_group("vision/cam_head")
        cg.create_dataset("colors", data=np.full((T, H, W, 3), 120, dtype=np.uint8))
        dset = cg.create_dataset("depths", data=np.full((T, H, W), 1.25, dtype=np.float32))
        dset.attrs["unit"] = "m"

    class _FakeDataset:
        created_kwargs = None

        def __init__(self):
            self._streaming_encoder = types.SimpleNamespace(crf=30)
            self.frames = []
            self.saved = 0
            self.finalized = False
            self.meta = types.SimpleNamespace(_close_writer=lambda: None)

        @classmethod
        def create(cls, **kwargs):
            cls.created_kwargs = kwargs
            return cls()

        def add_frame(self, frame):
            self.frames.append(frame)

        def save_episode(self):
            self.saved += 1

        def stop_image_writer(self):
            pass

        def finalize(self):
            self.finalized = True

    open_calls = []
    real_h5_file = h5py.File

    def _counting_open(path, *args, **kwargs):
        open_calls.append(str(path))
        return real_h5_file(path, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", _counting_open)
    orig_argv = list(sys.argv)

    # 1. Asymmetric state (22D) vs action (21D) + depth in single HDF5 open per episode
    state_keys = (*export.NATIVE_WHOLEBODY_STATE_KEYS, "base_pose")
    action_keys = (*export.NATIVE_WHOLEBODY_STATE_KEYS, "base_velocity")
    ds_holder = {}
    orig_create = _FakeDataset.create

    def _capture_create(**kwargs):
        inst = orig_create(**kwargs)
        ds_holder["ds"] = inst
        return inst

    _FakeDataset.create = classmethod(lambda cls, **kw: _capture_create(**kw))
    res = ne.convert_native(
        "ds.pick.g1d_test",
        "test_repo",
        10,
        tmp_path / "out",
        data_root=data_root,
        env_cfg_root=env_cfg_root,
        robot_info_path=env_cfg_root / "robot" / "_robot_info.json",
        cameras=["cam_head"],
        state_keys=state_keys,
        action_keys=action_keys,
        depth_cameras=["cam_head"],
        lerobot_dataset_cls=_FakeDataset,
        decode_fn=lambda x: x,
    )
    assert sys.argv == orig_argv
    assert res["converted"] == 1 and res["failures"] == []
    assert res["fps"] == 30 and res["image_hw"] == (H, W)
    # 1 probe open + 1 episode open (no second open for depth!)
    assert len(open_calls) == 2
    ds = ds_holder["ds"]
    assert ds.saved == 1 and ds.finalized is True
    assert ds._streaming_encoder.crf == 18
    kw = _FakeDataset.created_kwargs
    assert kw["robot_type"] == "unified_robot" and kw["fps"] == 30
    assert kw["features"]["observation.state"]["shape"] == (22,)
    assert kw["features"]["action"]["shape"] == (21,)
    assert kw["features"]["observation.state"]["names"][0][-3:] == ["base_x", "base_y", "base_yaw"]
    assert kw["features"]["action"]["names"][0][-2:] == ["base_vx", "base_vyaw"]
    assert "observation.images.cam_high" in kw["features"]
    # Depth is kept out of LeRobot's 8-bit RGB StreamingVideoEncoder and written losslessly as FFV1 gray16le .mkv
    assert "observation.depth.cam_high" not in kw["features"]
    full_feats = ne.build_features(
        kw["features"]["observation.state"]["names"][0],
        kw["features"]["action"]["names"][0],
        {"cam_high": "cam_head"},
        {"cam_high": "cam_head"},
        image_height=H,
        image_width=W,
        fps=30,
    )
    assert full_feats["observation.depth.cam_high"]["dtype"] == "video"
    assert full_feats["observation.depth.cam_high"]["shape"] == (1, H, W)
    assert full_feats["observation.depth.cam_high"]["info"]["video.codec"] == "ffv1"
    assert full_feats["observation.depth.cam_high"]["info"]["video.pix_fmt"] == "gray16le"
    assert len(ds.frames) == T
    assert ds.frames[0]["observation.state"].shape == (22,)
    assert ds.frames[0]["action"].shape == (21,)
    assert "observation.depth.cam_high" not in ds.frames[0]
    mkv_path = tmp_path / "out" / "test_repo" / "videos" / "observation.depth.cam_high" / "chunk-000" / "file-000.mkv"
    assert mkv_path.is_file()
    decoded_depth = export.depth_video.decode_depth_ffv1_mkv(mkv_path)
    assert decoded_depth.shape == (T, H, W) and decoded_depth.dtype == np.uint16
    assert np.all(decoded_depth == 1250)

    # 2. Symmetric 16D & 19D WB metadata planning parity
    plan16 = ne.plan_target_metadata(
        [("ds", "pick", "g1d_test")],
        env_cfg_root=env_cfg_root,
        robot_info_path=env_cfg_root / "robot" / "_robot_info.json",
    )
    assert plan16["target_state_dims"] == [8, 8] and len(plan16["state_motors"]) == 16
    plan19 = ne.plan_target_metadata(
        [("ds", "pick", "g1d_test")],
        env_cfg_root=env_cfg_root,
        robot_info_path=env_cfg_root / "robot" / "_robot_info.json",
        state_keys=export.NATIVE_WHOLEBODY_STATE_KEYS,
    )
    assert plan19["target_state_dims"] == [8, 8, 2, 1]
    assert plan19["state_motors"][-3:] == ["waist_yaw", "waist_pitch", "lift_height"]

    # 3. OFW_EXPORT_LEGACY=1 routes export.convert() to _convert_legacy
    called = []
    monkeypatch.setenv("OFW_EXPORT_LEGACY", "1")
    monkeypatch.setattr(export, "_convert_legacy", lambda *a, **k: called.append((a, k)))
    export.convert("ds.pick.g1d_test", "r", 1, tmp_path / "out")
    assert len(called) == 1
