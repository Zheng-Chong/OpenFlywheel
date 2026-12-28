"""CPU tests for default depth rendering configs, lossless 16-bit LeRobot depth export, and QA depth gate."""

from __future__ import annotations

import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import depth_video, export  # noqa: E402


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _write_depth_hdf5(
    path: Path, *, frames: int = 4, hw: tuple[int, int] = (24, 32), cameras=("cam_head", "cam_left_wrist")
):
    h, w = hw
    with h5py.File(path, "w") as f:
        for group in ("state", "action"):
            f.create_dataset(f"{group}/left_arm_joint_states", data=np.zeros((frames, 7), dtype=np.float32))
            f.create_dataset(f"{group}/left_ee_joint_states", data=np.zeros((frames, 1), dtype=np.float32))
            f.create_dataset(f"{group}/right_arm_joint_states", data=np.zeros((frames, 7), dtype=np.float32))
            f.create_dataset(f"{group}/right_ee_joint_states", data=np.zeros((frames, 1), dtype=np.float32))
        for ci, cam in enumerate(cameras):
            jpegs = [_encode_jpeg(np.full((h, w, 3), 80 + 20 * ci + t, dtype=np.uint8)) for t in range(frames)]
            max_len = max(len(b) for b in jpegs)
            arr = np.zeros((frames,), dtype=f"S{max_len}")
            for t, b in enumerate(jpegs):
                arr[t] = b
            f.create_dataset(f"vision/{cam}/colors", data=arr)
            # Include boundary values: 0, <32.767m, >32.768m (tests signed int16 bit-view wrap!), NaN, negative
            depth = np.linspace(0.15 + 0.1 * ci, 45.0, frames * h * w, dtype=np.float32).reshape(frames, h, w)
            depth[0, 0, 0] = np.nan
            depth[0, 0, 1] = -0.5
            depth[0, 0, 2] = 32.768
            depth[0, 0, 3] = 65.535
            ds = f.create_dataset(f"vision/{cam}/depths", data=depth, dtype=np.float32)
            ds.attrs["unit"] = "m"
    quality = {
        "accepted": True,
        "frames": frames,
        "hold_frames": 2,
        "stable_frames": 2,
        "fps": 30,
        "task": "g1d_pour_beans_plus",
        "plugin": "g1d_pour_beans_plus_v3",
        "acceptance_version": "plus_v3",
        "env_cfg": "g1d_beans_rigid_collect",
        "config_name": "g1d",
        "physics_dt": 1 / 600,
        "instruction": "pour beans",
        "layout_seed": 4110,
        "layout_id": 0,
        "planned_poses": {},
        "cameras": list(cameras),
        "state_keys": list(export.STANDARD_STATE_KEYS),
        "depth": {
            "cameras": list(cameras),
            "unit": "m",
            "dtype": "float32",
            "shapes": {c: [h, w] for c in cameras},
        },
    }
    return quality


def test_depth_m_to_uint16_mm_and_png_bit_exact_round_trip():
    depth_m = np.array(
        [[np.nan, np.inf, -1.0, 0.0], [0.001, 1.2345, 32.768, 70.0]],
        dtype=np.float32,
    )
    u16 = export.depth_m_to_uint16_mm(depth_m)
    assert u16.dtype == np.uint16
    assert u16.tolist() == [[0, 0, 0, 0], [1, 1234, 32768, 65535]]

    # Lossless 16-bit PNG round-trip + int16 bit-view decoding (as torchvision/lerobot 0.4.4 returns)
    pil_img = export.depth_uint16_to_pil(u16)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    reloaded = Image.open(buf)
    assert np.array_equal(export.decode_lerobot_depth_uint16(reloaded), u16)

    as_int16_chw = u16.view(np.int16)[None, :, :]
    assert np.array_equal(export.decode_lerobot_depth_uint16(as_int16_chw), u16)

    # Nearest-neighbor resize preserves exact discrete values without smearing
    resized = export.depth_m_to_uint16_mm(depth_m, target_hw=(4, 8))
    assert resized.shape == (4, 8)
    assert set(np.unique(resized)).issubset(set(np.unique(u16)))


def test_require_depth_gate_rejects_missing_or_partial_depth(tmp_path: Path):
    h5 = tmp_path / "ep0.hdf5"
    q = _write_depth_hdf5(h5, cameras=("cam_head", "cam_left_wrist"))

    # Full depth passes
    assert export.depth_cameras_from_chosen([(h5, q)], require_depth=True) == ["cam_head", "cam_left_wrist"]
    export.check_raw_episodes([(h5, q)], require_depth=True)

    # Missing depth rejected when require_depth=True, allowed when require_depth=False
    q_no_depth = dict(q)
    q_no_depth.pop("depth")
    with pytest.raises(ValueError, match="--allow-no-depth"):
        export.check_raw_episodes([(h5, q_no_depth)], require_depth=True)
    export.check_raw_episodes([(h5, q_no_depth)], require_depth=False)

    # Partial depth rejected when require_depth=True
    q_partial = dict(
        q, depth={"cameras": ["cam_head"], "unit": "m", "dtype": "float32", "shapes": {"cam_head": [24, 32]}}
    )
    with pytest.raises(ValueError, match="do not cover all recorded cameras"):
        export.check_raw_episodes([(h5, q_partial)], require_depth=True)


@pytest.mark.parametrize("native_mm", [False, True])
def test_patch_converter_and_verify_lossless_depth_round_trip(tmp_path: Path, native_mm):
    h5 = tmp_path / "episode_000000.hdf5"
    q = _write_depth_hdf5(h5, frames=3, hw=(24, 32), cameras=("cam_head", "cam_left_wrist"))
    if native_mm:
        from scripts.datagen import collect

        with h5py.File(h5, "r+") as f:
            for cam in q["cameras"]:
                key = f"vision/{cam}/depths"
                mm = collect.depth_m_to_uint16_mm(f[key][:])
                del f[key]
                collect._write_depth_streams(f, {cam: {"depths": mm}}, 3)
        q["depth"].update(unit="mm", dtype="uint16", depth_scale=0.001)
    export.check_raw_episodes([(h5, q)], require_depth=True)
    schema = export.lerobot_feature_schema(q, image_hw=(24, 32))
    assert schema["observation.depth.cam_high"]["dtype"] == "video"
    assert schema["observation.depth.cam_high"]["shape"] == (1, 24, 32)
    assert schema["observation.depth.cam_high"]["names"] == ["channels", "height", "width"]
    assert schema["observation.depth.cam_high"]["info"]["video.codec"] == "ffv1"
    assert schema["observation.depth.cam_high"]["info"]["video.pix_fmt"] == "gray16le"
    assert schema["observation.depth.cam_left_wrist"]["dtype"] == "video"

    # Build minimal stub converter & stub LeRobotDataset capturing PNG-encoded frames
    captured_features = {}
    stored_frames = []

    class _StubLeRobotDataset:
        def __init__(self, features):
            self.features = features
            self.fps = 30
            self.num_episodes = 1
            self.num_frames = 0
            self.meta = SimpleNamespace(
                episodes=[{"dataset_from_index": 0, "dataset_to_index": 3, "tasks": [q["instruction"]]}]
            )

        @classmethod
        def create(cls, **kwargs):
            captured_features.update(kwargs["features"])
            return cls(kwargs["features"])

        def add_frame(self, frame):
            # Simulate PNG encode -> int16 tensor decode (exact lerobot 0.4.4 behavior)
            stored = dict(frame)
            for k, v in list(stored.items()):
                if k.startswith(export.DEPTH_FEATURE_PREFIX):
                    buf = io.BytesIO()
                    v.save(buf, format="PNG")
                    buf.seek(0)
                    arr_u16 = np.asarray(Image.open(buf), dtype=np.uint16)
                    stored[k] = arr_u16.view(np.int16)[None, :, :]
            stored_frames.append(stored)
            self.num_frames = len(stored_frames)

        def __getitem__(self, idx):
            row = stored_frames[idx]

            class _Arr:
                def __init__(self, a):
                    self._a = a
                    self.shape = a.shape

                def numpy(self):
                    return self._a

            out = {
                "episode_index": 0,
                "frame_index": idx,
                "observation.state": _Arr(row["observation.state"]),
                "action": _Arr(row["action"]),
            }
            for k, v in row.items():
                if k.startswith("observation.images."):
                    out[k] = _Arr(v.transpose(2, 0, 1).astype(np.float32) / 255.0)
                elif k.startswith(export.DEPTH_FEATURE_PREFIX):
                    out[k] = _Arr(v)
            return out

    def _create_empty_dataset(repo_id, robot_type, motors, fps, mode="video", *, image_height=24, image_width=32):
        feats = {
            "observation.state": {"dtype": "float32", "shape": (16,)},
            "action": {"dtype": "float32", "shape": (16,)},
            "observation.images.cam_high": {"dtype": mode, "shape": (3, image_height, image_width)},
            "observation.images.cam_left_wrist": {"dtype": mode, "shape": (3, image_height, image_width)},
        }
        return stub_converter.LeRobotDataset.create(features=feats)

    def _convert_one(input_path, dataset, data_type, data_version, cur_dims, tgt_dims, image_height, image_width):
        with h5py.File(input_path, "r") as f:
            for t in range(3):
                frame = {
                    "observation.state": np.zeros(16, dtype=np.float32),
                    "action": np.zeros(16, dtype=np.float32),
                    "task": q["instruction"],
                }
                for lr_cam, raw_cam in (("cam_high", "cam_head"), ("cam_left_wrist", "cam_left_wrist")):
                    raw_jpg = bytes(f[f"vision/{raw_cam}/colors"][t]).rstrip(b"\x00")
                    frame[f"observation.images.{lr_cam}"] = np.asarray(Image.open(io.BytesIO(raw_jpg)), dtype=np.uint8)
                dataset.add_frame(frame)

    stub_converter = SimpleNamespace(
        DEFAULT_IMAGE_HEIGHT=24,
        DEFAULT_IMAGE_WIDTH=32,
        CAMERA_CANDIDATES={},
        LeRobotDataset=_StubLeRobotDataset,
        create_empty_dataset=_create_empty_dataset,
        convert_one=_convert_one,
    )

    export.patch_converter(stub_converter, cameras=q["cameras"], depth_cameras=q["depth"]["cameras"])
    ds = stub_converter.create_empty_dataset("demo", "unified_robot", [], 30, image_height=24, image_width=32)
    assert "observation.depth.cam_high" in captured_features
    assert "observation.depth.cam_left_wrist" in captured_features
    stub_converter.convert_one(h5, ds, "sim", "v1.0", [8, 8], [8, 8], 24, 32)

    lr_pkg = ModuleType("lerobot")
    lr_ds_pkg = ModuleType("lerobot.datasets")
    lr_ds_mod = ModuleType("lerobot.datasets.lerobot_dataset")
    lr_ds_mod.LeRobotDataset = lambda name, root: ds
    xp_pkg = ModuleType("XPolicyLab")
    xp_utils = ModuleType("XPolicyLab.utils")
    xp_proc = ModuleType("XPolicyLab.utils.process_data")
    xp_proc.decode_image_bit = lambda buf: np.asarray(
        Image.open(io.BytesIO(bytes(buf).rstrip(b"\x00"))), dtype=np.uint8
    )
    with patch.dict(
        sys.modules,
        {
            "lerobot": lr_pkg,
            "lerobot.datasets": lr_ds_pkg,
            "lerobot.datasets.lerobot_dataset": lr_ds_mod,
            "XPolicyLab": xp_pkg,
            "XPolicyLab.utils": xp_utils,
            "XPolicyLab.utils.process_data": xp_proc,
        },
    ):
        ver = export.verify(tmp_path, "demo", [(h5, q)], require_depth=True)
    assert ver["status"] == "verified"
    assert ver["depth_cameras"] == ["cam_high", "cam_left_wrist"]
    assert ver["depth_encoding"] == "png_uint16_mm"


def test_camera_and_env_configs_enable_depth_by_default():
    for cam_yml in (
        ROOT / "env_cfg/camera/g1d_camera.yml",
        ROOT / "env_cfg/camera/g1d_counter_mobile_camera.yml",
        ROOT / "env_cfg/camera/g1d_dexhands_camera.yml",
    ):
        cfg = yaml.safe_load(cam_yml.read_text(encoding="utf-8"))
        annotator = cfg["annotator"]
        for cam_name, cam_cfg in annotator.items():
            if cam_name == "common":
                continue
            assert "distance_to_image_plane_capture" in cam_cfg, f"{cam_yml} missing depth annotator for {cam_name}"
            assert cam_cfg["distance_to_image_plane_capture"]["type"] == "distance_to_image_plane"

    depth_cameras = {"g1d_camera", "g1d_counter_mobile_camera", "g1d_dexhands_camera"}
    depth_exempt = {"g1d_shenzhen_lab_cloth.yml"}
    for env_yml in sorted((ROOT / "env_cfg").glob("*.yml")):
        if env_yml.name in depth_exempt or env_yml.stem.endswith("_fast"):
            continue
        cfg = yaml.safe_load(env_yml.read_text(encoding="utf-8")) or {}
        cam_name = (cfg.get("config") or {}).get("camera")
        vision = (cfg.get("observation") or {}).get("vision") or {}
        if "depth" in vision and cam_name in depth_cameras:
            assert vision["depth"] is True, f"{env_yml} has observation.vision.depth={vision['depth']!r}"


@pytest.mark.parametrize("hw", [(2, 3), (17, 23), (64, 80)])
def test_ffv1_gray16le_mkv_codec_bit_exact_boundaries_and_concat(tmp_path: Path, hw: tuple[int, int]):
    h, w = hw
    t = 6
    rng = np.random.default_rng(1234 + h * 100 + w)
    frames = rng.integers(0, 65536, size=(t, h, w), dtype=np.uint16)
    # Force exact uint16 / signed-int16 boundary pixels
    boundary_vals = [0, 1, 520, 1234, 32767, 32768, 65534, 65535]
    flat0 = frames[0].reshape(-1)
    for idx, val in enumerate(boundary_vals[: len(flat0)]):
        flat0[idx] = np.uint16(val)

    blob = depth_video.encode_depth_ffv1_mkv(frames, fps=30, gop=3)
    assert blob.startswith(depth_video.EBML_MAGIC)

    # Full decode, sparse frame_indices decode, and timestamp decode must all be 100% bit-exact (0 mm error)
    dec_all = depth_video.decode_depth_ffv1_mkv(blob, expected_hw=(h, w), fps_hint=30.0)
    np.testing.assert_array_equal(dec_all, frames)

    dec_sparse = depth_video.decode_depth_ffv1_mkv(blob, frame_indices=[5, 0, 3], expected_hw=(h, w), fps_hint=30.0)
    np.testing.assert_array_equal(dec_sparse, frames[[5, 0, 3]])

    dec_ts = depth_video.decode_depth_ffv1_mkv(
        blob,
        timestamps=[0.0, 2.0 / 30.0, 5.0 / 30.0],
        tolerance_s=0.02,
        expected_hw=(h, w),
        fps_hint=30.0,
    )
    np.testing.assert_array_equal(dec_ts, frames[[0, 2, 5]])

    # Stream-copy concatenation of two FFV1 .mkv chapters must preserve every frame bit-exact
    p1 = depth_video.write_depth_ffv1_mkv(tmp_path / "c0.mkv", frames[:3], fps=30, gop=2)
    p2 = depth_video.write_depth_ffv1_mkv(tmp_path / "c1.mkv", frames[3:], fps=30, gop=2)
    merged = depth_video.concatenate_ffv1_mkv_files([p1, p2], tmp_path / "merged.mkv")
    dec_merged = depth_video.decode_depth_ffv1_mkv(merged)
    np.testing.assert_array_equal(dec_merged, frames)


def test_hdf5_ffv1_and_legacy_3d_depth_readers_and_corruption_gates(tmp_path: Path):
    depth_m = np.array(
        [
            [[0.0, 0.52, 32.768, 65.535], [np.nan, -1.0, 0.001, 1.25]],
            [[0.333, 0.777, 12.345, 40.0], [2.5, 3.5, 4.5, 5.5]],
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        ],
        dtype=np.float32,
    )
    expected_u16 = export.depth_m_to_uint16_mm(depth_m)
    q = {"frames": 3, "depth": {"cameras": ["cam_head"], "shapes": {"cam_head": [2, 4]}}}

    h5_ffv1 = tmp_path / "ffv1.hdf5"
    with h5py.File(h5_ffv1, "w") as f:
        depth_video.write_hdf5_depth_dataset(f, "cam_head", depth_m, 3, fps=30)
    with h5py.File(h5_ffv1, "r") as f:
        ds = f["vision/cam_head/depths"]
        meta = depth_video.inspect_hdf5_depth_dataset(ds)
        assert meta["encoding"] == "ffv1_mkv" and meta["frames"] == 3 and meta["shape_hw"] == (2, 4)
        export._check_depth_hdf5(f, h5_ffv1, q)
        np.testing.assert_array_equal(depth_video.read_hdf5_depth_uint16(ds), expected_u16)
        # Out-of-order + duplicate sparse indices
        np.testing.assert_array_equal(
            depth_video.read_hdf5_depth_uint16(ds, indices=[2, 0, 2]),
            expected_u16[[2, 0, 2]],
        )
        resized = depth_video.read_hdf5_depth_uint16(ds, indices=[0], target_hw=(4, 8))
        assert resized.shape == (1, 4, 8) and resized.dtype == np.uint16

    # Legacy 3D uint16 with out-of-order/duplicate indices
    h5_leg = tmp_path / "leg_u16.hdf5"
    with h5py.File(h5_leg, "w") as f:
        ds = f.create_dataset("vision/cam_head/depths", data=expected_u16)
        ds.attrs["unit"] = "mm"
    with h5py.File(h5_leg, "r") as f:
        np.testing.assert_array_equal(
            depth_video.read_hdf5_depth_uint16(f["vision/cam_head/depths"], indices=[2, 0, 2]),
            expected_u16[[2, 0, 2]],
        )

    # Corrupt EBML header in ffv1_mkv dataset must be rejected by _check_depth_hdf5
    with h5py.File(h5_ffv1, "r+") as f:
        f["vision/cam_head/depths"][:4] = np.array([0, 0, 0, 0], dtype=np.uint8)
    with h5py.File(h5_ffv1, "r") as f, pytest.raises(ValueError, match="EBML header"):
        export._check_depth_hdf5(f, h5_ffv1, q)


def test_ffv1_depth_chapter_writer_rotation_and_verify_round_trip(tmp_path: Path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.datagen import collect

    pyav_or_none = None
    try:
        import av as _real_av

        pyav_or_none = _real_av
    except ImportError:
        pass

    h, w, frames = 24, 32, 4
    chosen = []
    for ep_i in range(3):
        h5_p = tmp_path / f"ep_{ep_i}.hdf5"
        q = _write_depth_hdf5(h5_p, frames=frames, hw=(h, w), cameras=("cam_head", "cam_left_wrist"))
        q["layout_id"] = ep_i
        with h5py.File(h5_p, "r+") as f:
            for cam in q["cameras"]:
                raw_m = f[f"vision/{cam}/depths"][:] + float(ep_i) * 0.25
                del f[f"vision/{cam}/depths"]
                collect._write_depth_streams(f, {cam: {"depths": raw_m}}, frames, fps=30)
        q["depth"].update(unit="mm", dtype="uint16", encoding="ffv1_mkv", codec="ffv1", pix_fmt="gray16le")
        chosen.append((h5_p, q))

    ds_dir = tmp_path / "lerobot_ffv1"
    (ds_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (ds_dir / "data" / "chunk-000").mkdir(parents=True)
    info = {
        "total_episodes": 3,
        "total_frames": 3 * frames,
        "fps": 30,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [16]},
            "action": {"dtype": "float32", "shape": [16]},
            "observation.images.cam_high": {"dtype": "video", "shape": [3, h, w]},
            "observation.images.cam_left_wrist": {"dtype": "video", "shape": [3, h, w]},
        },
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (ds_dir / "meta" / "stats.json").write_text("{}", encoding="utf-8")

    ep_table = pa.table(
        {
            "episode_index": [0, 1, 2],
            "dataset_from_index": [0, frames, 2 * frames],
            "dataset_to_index": [frames, 2 * frames, 3 * frames],
            "tasks": [["pour beans"], ["pour beans"], ["pour beans"]],
            "data/chunk_index": [0, 0, 0],
            "data/file_index": [0, 0, 0],
            "videos/observation.images.cam_high/chunk_index": [0, 0, 0],
            "videos/observation.images.cam_high/file_index": [0, 0, 0],
            "videos/observation.images.cam_high/from_timestamp": [0.0, frames / 30.0, 2 * frames / 30.0],
            "videos/observation.images.cam_left_wrist/chunk_index": [0, 0, 0],
            "videos/observation.images.cam_left_wrist/file_index": [0, 0, 0],
            "videos/observation.images.cam_left_wrist/from_timestamp": [0.0, frames / 30.0, 2 * frames / 30.0],
        }
    )
    pq.write_table(ep_table, ds_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    rows_idx = list(range(3 * frames))
    data_table = pa.table(
        {
            "index": rows_idx,
            "episode_index": [i // frames for i in rows_idx],
            "frame_index": [i % frames for i in rows_idx],
            "observation.state": [[0.0] * 16 for _ in rows_idx],
            "action": [[0.0] * 16 for _ in rows_idx],
        }
    )
    pq.write_table(data_table, ds_dir / "data" / "chunk-000" / "file-000.parquet")

    # Force chapter rotation by setting tiny max_file_size_mb so ep 0+1 concatenate or rotate into file-001.mkv
    writer = depth_video.Ffv1DepthChapterWriter(
        ds_dir,
        ["cam_high", "cam_left_wrist"],
        fps=30,
        height=h,
        width=w,
        max_file_size_mb=0.003,  # ~3 KB forces chapter rotation after episode 0/1
    )
    for h5_p, _ in chosen:
        with h5py.File(h5_p, "r") as f:
            writer.add_episode(
                {
                    "cam_high": depth_video.read_hdf5_depth_uint16(f["vision/cam_head/depths"]),
                    "cam_left_wrist": depth_video.read_hdf5_depth_uint16(f["vision/cam_left_wrist/depths"]),
                },
                frames,
            )
    writer.finalize_metadata()

    updated_info = json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert updated_info["depth_video_path"] == depth_video.DEFAULT_DEPTH_VIDEO_PATH
    assert updated_info["features"]["observation.depth.cam_high"]["info"]["video.codec"] == "ffv1"
    updated_stats = json.loads((ds_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert "observation.depth.cam_high" in updated_stats
    updated_ep_tbl = pq.read_table(ds_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    file_idxs = updated_ep_tbl.column("videos/observation.depth.cam_high/file_index").to_pylist()
    assert max(file_idxs) >= 1  # rotated across multiple .mkv chapter files!

    # Build stub LeRobotDataset reading real FFV1 .mkv chapters via decode_depth_ffv1_mkv
    ep_rows = updated_ep_tbl.to_pylist()

    class _Arr:
        def __init__(self, a):
            self._a = a
            self.shape = a.shape

        def numpy(self):
            return self._a

    class _Ffv1StubDataset:
        def __init__(self, name, root=None):
            self.features = updated_info["features"]
            self.fps = 30
            self.num_episodes = 3
            self.num_frames = 3 * frames
            self.meta = SimpleNamespace(
                info=updated_info,
                episodes=ep_rows,
                data_path=updated_info["data_path"],
                video_path=updated_info["video_path"],
            )

        def __getitem__(self, row_idx):
            ep_i = row_idx // frames
            rel = row_idx % frames
            h5_p, _ = chosen[ep_i]
            out = {
                "episode_index": ep_i,
                "frame_index": rel,
                "observation.state": _Arr(np.zeros(16, dtype=np.float32)),
                "action": _Arr(np.zeros(16, dtype=np.float32)),
            }
            with h5py.File(h5_p, "r") as f:
                for lr_cam, raw_cam in (("cam_high", "cam_head"), ("cam_left_wrist", "cam_left_wrist")):
                    raw_jpg = bytes(f[f"vision/{raw_cam}/colors"][rel]).rstrip(b"\x00")
                    rgb = np.asarray(Image.open(io.BytesIO(raw_jpg)), dtype=np.uint8)
                    out[f"observation.images.{lr_cam}"] = _Arr(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
            ep_meta = ep_rows[ep_i]
            for d_cam in ("cam_high", "cam_left_wrist"):
                dk = f"observation.depth.{d_cam}"
                c_i = ep_meta[f"videos/{dk}/chunk_index"]
                f_i = ep_meta[f"videos/{dk}/file_index"]
                ts = float(ep_meta[f"videos/{dk}/from_timestamp"]) + rel / 30.0
                mkv_p = ds_dir / depth_video.resolve_lerobot_video_relpath(updated_info, dk, c_i, f_i, root=ds_dir)
                u16 = depth_video.decode_depth_ffv1_mkv(mkv_p, timestamps=[ts], tolerance_s=0.02, fps_hint=30.0)[0]
                out[dk] = _Arr(u16.view(np.int16)[None, :, :])
            return out

    lr_pkg = ModuleType("lerobot")
    lr_ds_pkg = ModuleType("lerobot.datasets")
    lr_ds_mod = ModuleType("lerobot.datasets.lerobot_dataset")
    lr_ds_mod.LeRobotDataset = _Ffv1StubDataset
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
    if pyav_or_none is not None:
        mods["av"] = pyav_or_none

    with patch.dict(sys.modules, mods):
        ver = export.verify(ds_dir, "demo", chosen, require_depth=True, workers=1, stream_video=False)
        assert ver["status"] == "verified"
        assert ver["depth_encoding"] == "ffv1_gray16le_mkv"

    # Also test _verify_video_file_job directly on one rotated FFV1 .mkv depth chapter
    ep0_meta = ep_rows[0]
    dk0 = "observation.depth.cam_high"
    mkv0 = ds_dir / depth_video.resolve_lerobot_video_relpath(
        updated_info,
        dk0,
        ep0_meta[f"videos/{dk0}/chunk_index"],
        ep0_meta[f"videos/{dk0}/file_index"],
        root=ds_dir,
    )
    res_block = export._verify_video_file_job(
        (
            dk0,
            "cam_head",
            mkv0,
            30,
            [(0, chosen[0][0], [0, 1, 2, 3], float(ep0_meta[f"videos/{dk0}/from_timestamp"]))],
            1,
        )
    )
    assert res_block == 0.0

    # Perturb 1 pixel by +1 mm inside mkv0 -> bit-exact check MUST catch max_err=1 mm!
    orig_u16 = depth_video.decode_depth_ffv1_mkv(mkv0)
    perturbed = orig_u16.copy()
    perturbed[0, 0, 2] = np.uint16(int(perturbed[0, 0, 2]) + 1)
    depth_video.write_depth_ffv1_mkv(mkv0, perturbed, fps=30)
    with pytest.raises(ValueError, match=r"lossless uint16 depth mismatch \(max_err=1 mm\)"):
        export._verify_video_file_job(
            (
                dk0,
                "cam_head",
                mkv0,
                30,
                [(0, chosen[0][0], [0, 1, 2, 3], float(ep0_meta[f"videos/{dk0}/from_timestamp"]))],
                1,
            )
        )
