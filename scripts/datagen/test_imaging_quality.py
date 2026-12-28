"""Unit and integration tests for offline imaging quality scanning, filtering, and boundary-sample export."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.observation_manager import imaging as sim_imaging  # noqa: E402
from scripts.datagen import audit, export, imaging_quality, qc_publish, twitch  # noqa: E402


def _tabletop_scene(h: int = 120, w: int = 160) -> np.ndarray:
    """Synthetic tabletop scene with wall, wood grain, dark robot edges, and high-contrast objects."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[: h // 4, :] = [190, 188, 182]
    img[h // 4 :, :, 0] = 145 + 12 * np.sin(yy[h // 4 :] / 6.0) + 6 * np.cos(xx[h // 4 :] / 15.0)
    img[h // 4 :, :, 1] = 120 + 10 * np.sin(yy[h // 4 :] / 6.0)
    img[h // 4 :, :, 2] = 95 + 7 * np.sin(yy[h // 4 :] / 6.0)
    # Dark robot arms at corners
    img[int(h * 0.55) :, : w // 6] = [38, 40, 44]
    img[int(h * 0.55) :, int(w * 5 / 6) :] = [42, 44, 48]
    # Distinct objects with crisp internal stripes
    img[int(h * 0.35) : int(h * 0.72), int(w * 0.25) : int(w * 0.45)] = [215, 65, 55]
    img[int(h * 0.40) : int(h * 0.68) : 4, int(w * 0.28) : int(w * 0.42)] = [245, 240, 235]
    img[int(h * 0.40) : int(h * 0.75), int(w * 0.52) : int(w * 0.72)] = [50, 145, 205]
    img[int(h * 0.44) : int(h * 0.70), int(w * 0.55) : int(w * 0.69) : 4] = [25, 45, 85]
    return np.clip(img, 0, 255).astype(np.uint8)


def _encode_jpeg(rgb: np.ndarray, *, quality: int = 92, pad_nul: int = 0) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    assert ok
    return buf.tobytes() + (b"\x00" * pad_nul)


def _write_raw_hdf5(
    hdf5_path: Path,
    cam_frames: dict[str, list[bytes]],
    quality: dict,
    *,
    write_motion: bool = True,
) -> None:
    hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    dt = h5py.vlen_dtype(np.dtype("uint8"))
    n = int(quality["frames"])
    with h5py.File(hdf5_path, "w") as f:
        for cam, jpegs in cam_frames.items():
            ds = f.create_dataset(f"vision/{cam}/colors", shape=(len(jpegs),), dtype=dt)
            for i, raw in enumerate(jpegs):
                ds[i] = np.frombuffer(raw, dtype=np.uint8)
        if write_motion:
            zeros_arm = np.zeros((n, 7), dtype=np.float32)
            zeros_ee = np.zeros((n, 1), dtype=np.float32)
            for side in ("left", "right"):
                f[f"state/{side}_arm_joint_states"] = zeros_arm
                f[f"action/{side}_arm_joint_states"] = zeros_arm
                f[f"state/{side}_ee_joint_states"] = zeros_ee
                f[f"action/{side}_ee_joint_states"] = zeros_ee
            f["privileged/steps"] = np.arange(n, dtype=np.int32)
    hdf5_path.with_suffix(".json").write_text(json.dumps(quality))


def _write_mp4(path: Path, rgb_frames: list[np.ndarray], fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb_frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened(), f"VideoWriter failed for {path}"
    try:
        for fr in rgb_frames:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _make_lerobot_video_dataset(
    root: Path,
    episodes_by_cam: dict[str, list[list[np.ndarray]]],
    *,
    fps: float = 10.0,
    inclusive_to_ts: bool = False,
    add_depth_feature: bool = False,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    cam_keys = sorted(episodes_by_cam)
    n_eps = len(episodes_by_cam[cam_keys[0]]) if cam_keys else 0
    h, w = episodes_by_cam[cam_keys[0]][0][0].shape[:2] if (cam_keys and n_eps) else (120, 160)

    features = {k: {"dtype": "video", "shape": [3, h, w]} for k in cam_keys}
    if add_depth_feature:
        features["observation.images.cam_high_depth"] = {"dtype": "video", "shape": [1, h, w]}
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": n_eps,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    lengths = [len(episodes_by_cam[cam_keys[0]][i]) for i in range(n_eps)] if cam_keys else []
    cols: dict[str, list] = {"episode_index": list(range(n_eps)), "length": lengths}
    for vkey in cam_keys:
        all_frames: list[np.ndarray] = []
        chunk_col, file_col, from_col, to_col = [], [], [], []
        cursor = 0
        for ep_frames in episodes_by_cam[vkey]:
            ep_len = len(ep_frames)
            all_frames.extend(ep_frames)
            chunk_col.append(0)
            file_col.append(0)
            from_col.append(cursor / fps)
            end_frame = (cursor + ep_len - 1) if inclusive_to_ts else (cursor + ep_len)
            to_col.append(end_frame / fps)
            cursor += ep_len
        if all_frames:
            _write_mp4(root / "videos" / vkey / "chunk-000" / "file-000.mp4", all_frames, fps=fps)
        cols[f"videos/{vkey}/chunk_index"] = chunk_col
        cols[f"videos/{vkey}/file_index"] = file_col
        cols[f"videos/{vkey}/from_timestamp"] = from_col
        cols[f"videos/{vkey}/to_timestamp"] = to_col

    if n_eps == 0:
        schema_cols = {
            "episode_index": pa.array([], type=pa.int64()),
            "length": pa.array([], type=pa.int64()),
        }
        for vkey in cam_keys:
            schema_cols[f"videos/{vkey}/chunk_index"] = pa.array([], type=pa.int64())
            schema_cols[f"videos/{vkey}/file_index"] = pa.array([], type=pa.int64())
            schema_cols[f"videos/{vkey}/from_timestamp"] = pa.array([], type=pa.float64())
            schema_cols[f"videos/{vkey}/to_timestamp"] = pa.array([], type=pa.float64())
        table = pa.table(schema_cols)
    else:
        table = pa.table(cols)
    pq.write_table(table, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")


def test_frame_metrics_detect_all_four_degradation_modes_and_pass_pr581_bounds():
    base = _tabletop_scene()

    # Clean L0 and tightened PR #581 L3 perturbations must NOT be flagged.
    for spec in (
        None,
        {"brightness": 1.28, "contrast": 1.20, "noise": 0.016, "seed": 1},
        {"brightness": 0.70, "contrast": 0.80, "noise": 0.016, "seed": 2},
        {"blur": 0.90, "noise": 0.016, "seed": 3},
        {"noise": 0.02, "seed": 4},
    ):
        fr = sim_imaging.perturb(base, spec, "cam_head", 0) if spec else base
        m = imaging_quality.frame_imaging_metrics(fr)
        flags = imaging_quality.frame_defect_flags(m)
        assert not any(flags.values()), (spec, m, flags)

    # 1. Severe overexposure / whiteout (clips R, G, AND B across tabletop)
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    m_over = imaging_quality.frame_imaging_metrics(over)
    assert m_over["white_clip_frac"] >= 0.80
    assert imaging_quality.frame_defect_flags(m_over)["overexposed"] is True

    # 2. Severe underexposure / blackout
    under = sim_imaging.perturb(base, {"brightness": 0.10}, "cam_head", 0)
    m_under = imaging_quality.frame_imaging_metrics(under)
    assert m_under["luma_mean"] <= 20.0
    assert imaging_quality.frame_defect_flags(m_under)["underexposed"] is True

    # 3. Dynamic-range collapse (washed-out flat gray)
    flat = sim_imaging.perturb(base, {"contrast": 0.08}, "cam_head", 0)
    m_flat = imaging_quality.frame_imaging_metrics(flat)
    assert m_flat["dynamic_range"] < 16.0
    assert m_flat["luma_std"] < 6.0
    assert imaging_quality.frame_defect_flags(m_flat)["low_contrast"] is True

    # 4. Severe blur BOTH without noise AND with heavy old-L3 Gaussian pixel noise (blur -> noise order!)
    blur_clean = sim_imaging.perturb(base, {"blur": 2.5}, "cam_head", 0)
    blur_noisy = sim_imaging.perturb(base, {"blur": 2.5, "noise": 0.04, "seed": 9}, "cam_head", 0)
    m_bc = imaging_quality.frame_imaging_metrics(blur_clean)
    m_bn = imaging_quality.frame_imaging_metrics(blur_noisy)
    assert imaging_quality.frame_defect_flags(m_bc)["blurry"] is True
    assert imaging_quality.frame_defect_flags(m_bn)["blurry"] is True
    # Confirm raw Laplacian would have been fooled by noise, while noise-subtracted sharpness caught it!
    assert m_bn["laplacian_var"] > m_bc["laplacian_var"] * 10.0
    assert m_bn["sharpness"] < imaging_quality.DEFAULT_MIN_SHARPNESS

    # Contrast-normalized sharpness separates dim-but-sharp from high-contrast-but-blurred
    dim_sharp = sim_imaging.perturb(base, {"brightness": 0.50, "contrast": 0.80}, "cam_head", 0)
    m_dim = imaging_quality.frame_imaging_metrics(dim_sharp)
    assert m_dim["sharpness_norm"] > m_bc["sharpness_norm"] * 5.0
    assert imaging_quality.frame_defect_flags(m_dim, min_sharpness=None, min_sharpness_norm=0.02)["blurry"] is False
    assert imaging_quality.frame_defect_flags(m_bc, min_sharpness=None, min_sharpness_norm=0.02)["blurry"] is True


def test_frame_metrics_edge_cases_and_threshold_validation():
    # Grayscale 2D, 1-channel 3D, RGBA 4-channel, and tiny images
    base = _tabletop_scene(32, 32)
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    rgba = np.dstack([base, np.full((32, 32, 1), 255, dtype=np.uint8)])
    m_gray = imaging_quality.frame_imaging_metrics(gray)
    m_gray1 = imaging_quality.frame_imaging_metrics(gray[:, :, None])
    m_rgba = imaging_quality.frame_imaging_metrics(rgba)
    assert m_gray["luma_mean"] == pytest.approx(m_gray1["luma_mean"], abs=1e-4)
    assert m_rgba["luma_mean"] == pytest.approx(imaging_quality.frame_imaging_metrics(base)["luma_mean"], abs=1e-4)

    for tiny in ((2, 2, 3), (4, 4, 3), (8, 8, 3)):
        m_t = imaging_quality.frame_imaging_metrics(np.full(tiny, 128, dtype=np.uint8))
        assert m_t["sharpness"] == 0.0

    # Invalid images
    with pytest.raises(ValueError, match="non-empty"):
        imaging_quality.frame_imaging_metrics(np.empty((0, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Expected 2D or 3D"):
        imaging_quality.frame_imaging_metrics(np.zeros((4, 4, 2), dtype=np.uint8))
    bad_nan = np.zeros((8, 8, 3), dtype=np.float32)
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        imaging_quality.frame_imaging_metrics(bad_nan)

    # Threshold validation
    m = imaging_quality.frame_imaging_metrics(base)
    with pytest.raises(ValueError, match="max_white_clip"):
        imaging_quality.frame_defect_flags(m, max_white_clip=1.5)
    with pytest.raises(ValueError, match="min_luma_mean"):
        imaging_quality.frame_defect_flags(m, min_luma_mean=230.0, max_luma_mean=220.0)
    with pytest.raises(ValueError, match="camera_mode"):
        imaging_quality.imaging_reasons({}, camera_mode="invalid")
    with pytest.raises(ValueError, match="min_bad_frame_ratio"):
        imaging_quality.imaging_reasons({}, min_bad_frame_ratio=0.0)

    # Sample frame indices edge cases
    assert imaging_quality.sample_frame_indices(0, 5) == []
    assert imaging_quality.sample_frame_indices(10, 0) == list(range(10))
    assert imaging_quality.sample_frame_indices(10, None) == list(range(10))
    assert imaging_quality.sample_frame_indices(10, 1) == [5]
    assert imaging_quality.sample_frame_indices(3, 5) == [0, 1, 2]
    assert imaging_quality.sample_frame_indices(101, 5) == [0, 25, 50, 75, 100]


def test_camera_aggregation_bad_ratio_camera_mode_and_threshold_override():
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    m_ok = imaging_quality.frame_imaging_metrics(base)
    m_bad = imaging_quality.frame_imaging_metrics(over)

    # Transient 1/5 bad frame (e.g., brief wrist occlusion) does NOT flag at default min_bad_frame_ratio=0.5
    transient = imaging_quality.aggregate_camera_metrics([m_ok, m_ok, m_bad, m_ok, m_ok])
    assert transient["bad_counts"]["overexposed"] == 1
    assert imaging_quality.imaging_reasons({"cam_left_wrist": transient}) == []
    # Lowering min_bad_frame_ratio to 0.2 catches it
    reasons_strict = imaging_quality.imaging_reasons({"cam_left_wrist": transient}, min_bad_frame_ratio=0.2)
    assert len(reasons_strict) == 1 and imaging_quality.reason_kind(reasons_strict[0]) == "overexposed"

    # Persistent bad camera: camera_mode="any" flags when 1/2 cameras fail, "all" requires both to fail
    clean_cam = imaging_quality.aggregate_camera_metrics([m_ok] * 5)
    bad_cam = imaging_quality.aggregate_camera_metrics([m_bad] * 5)
    any_reasons = imaging_quality.imaging_reasons({"cam_head": clean_cam, "cam_left_wrist": bad_cam}, camera_mode="any")
    assert len(any_reasons) > 0
    assert imaging_quality.imaging_reasons({"cam_head": clean_cam, "cam_left_wrist": bad_cam}, camera_mode="all") == []
    all_reasons = imaging_quality.imaging_reasons({"cam_head": bad_cam, "cam_left_wrist": bad_cam}, camera_mode="all")
    assert len(all_reasons) > 0

    # Order-statistic margin matches min_bad_frame_ratio=0.2 (1/5 bad frame -> positive margin)
    transient_strict = imaging_quality.aggregate_camera_metrics(
        [m_ok, m_ok, m_bad, m_ok, m_ok], min_bad_frame_ratio=0.2
    )
    assert transient_strict["margins"]["overexposed"] > 0.0
    assert transient["margins"]["overexposed"] <= 0.0

    # Disabling overexposed & other checks clears an overexposed camera even when bad_counts were precomputed
    assert (
        imaging_quality.imaging_reasons(
            {"cam_head": bad_cam},
            max_white_clip=None,
            max_luma_mean=None,
            dimmed_min_ceil_clip=None,
            min_dynamic_range=None,
            min_luma_std=None,
            min_sharpness=None,
        )
        == []
    )


def test_scan_raw_hdf5_corrupt_jpeg_and_boundary_sample_export(tmp_path: Path):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    under = sim_imaging.perturb(base, {"brightness": 0.10}, "cam_head", 0)
    blur = sim_imaging.perturb(base, {"blur": 2.6, "noise": 0.03, "seed": 5}, "cam_head", 0)
    mild_bright = sim_imaging.perturb(base, {"brightness": 1.6}, "cam_head", 0)

    seed_dir = tmp_path / "run1" / "seed100"
    base_q = {
        "accepted": True,
        "frames": 6,
        "fps": 30,
        "env_cfg": "g1d",
        "layout_seed": 100,
        "cameras": ["cam_head", "cam_left_wrist"],
    }

    # ep 0: clean (NUL-padded JPEG buffer)
    _write_raw_hdf5(
        seed_dir / "episode_000000.hdf5",
        {"cam_head": [_encode_jpeg(base, pad_nul=16)] * 6, "cam_left_wrist": [_encode_jpeg(base)] * 6},
        {**base_q, "layout_id": 0},
    )
    # ep 1: mild bright (clean borderline for overexposed)
    _write_raw_hdf5(
        seed_dir / "episode_000001.hdf5",
        {"cam_head": [_encode_jpeg(mild_bright)] * 6, "cam_left_wrist": [_encode_jpeg(base)] * 6},
        {**base_q, "layout_id": 1},
    )
    # ep 2: overexposed
    _write_raw_hdf5(
        seed_dir / "episode_000002.hdf5",
        {"cam_head": [_encode_jpeg(over)] * 6, "cam_left_wrist": [_encode_jpeg(base)] * 6},
        {**base_q, "layout_id": 2},
    )
    # ep 3: underexposed
    _write_raw_hdf5(
        seed_dir / "episode_000003.hdf5",
        {"cam_head": [_encode_jpeg(under)] * 6, "cam_left_wrist": [_encode_jpeg(under)] * 6},
        {**base_q, "layout_id": 3},
    )
    # ep 4: blurry
    _write_raw_hdf5(
        seed_dir / "episode_000004.hdf5",
        {"cam_head": [_encode_jpeg(blur)] * 6, "cam_left_wrist": [_encode_jpeg(base)] * 6},
        {**base_q, "layout_id": 4},
    )
    # ep 5: corrupt JPEG (should be flagged as decode_error without crashing scan)
    _write_raw_hdf5(
        seed_dir / "episode_000005.hdf5",
        {"cam_head": [b"\xff\xd8truncated"] * 6, "cam_left_wrist": [_encode_jpeg(base)] * 6},
        {**base_q, "layout_id": 5},
    )
    # ep 6: rejected episode (skipped when accepted_only=True)
    _write_raw_hdf5(
        seed_dir / "episode_000006.hdf5",
        {"cam_head": [_encode_jpeg(over)] * 6, "cam_left_wrist": [_encode_jpeg(over)] * 6},
        {**base_q, "accepted": False, "layout_id": 6},
    )

    samples_dir = tmp_path / "raw_samples"
    rep = imaging_quality.scan_raw(
        tmp_path / "run1",
        workers=2,
        export_samples=samples_dir,
        samples_per_bucket=2,
    )
    assert rep["source_type"] == "raw_hdf5"
    assert rep["episodes"] == 6
    assert rep["imaging_episodes"] == 4
    assert rep["clean_episodes"] == 2
    assert rep["excluded_episode_indices"] == [2, 3, 4, 5]
    assert rep["by_reason"]["overexposed"] >= 1
    assert rep["by_reason"]["underexposed"] >= 1
    assert rep["by_reason"]["blurry"] >= 1
    assert rep["by_reason"]["decode_error"] == 1
    assert "luma_mean_max" in rep["metric_distributions"]
    assert "cam_head" in rep["per_camera_distributions"]
    assert rep["samples_exported"] > 0

    # Verify exported sample manifest, HTML review sheet, and PNG files
    manifest = json.loads((samples_dir / "manifest.json").read_text())
    assert (samples_dir / "index.html").is_file()
    over_cat = manifest["categories"]["overexposed"]
    assert [s["episode_index"] for s in over_cat["flagged"]] == [2]
    # Borderline clean should rank ep 1 (mild_bright) ahead of ep 0 (base)
    assert over_cat["borderline_clean"][0]["episode_index"] == 1
    for item in over_cat["flagged"] + over_cat["borderline_clean"]:
        img_path = samples_dir / item["image"]
        assert img_path.is_file()
        loaded = cv2.imread(str(img_path))
        assert loaded is not None and loaded.shape == base.shape

    # accepted_only=False includes ep 6
    rep_all = imaging_quality.scan_raw(tmp_path / "run1", accepted_only=False)
    assert rep_all["episodes"] == 7
    assert rep_all["imaging_episodes"] == 5

    # Camera filter using alias ("cam_high" matches raw "cam_head") ignores bad wrist camera
    _write_raw_hdf5(
        seed_dir / "episode_000007.hdf5",
        {"cam_head": [_encode_jpeg(base)] * 6, "cam_left_wrist": [_encode_jpeg(over)] * 6},
        {**base_q, "layout_id": 7},
    )
    cams_head_only, reasons_head_only = imaging_quality.check_hdf5_episode(
        seed_dir / "episode_000007.hdf5",
        {**base_q, "layout_id": 7},
        cameras="cam_high",
    )
    assert list(cams_head_only) == ["cam_head"]
    assert reasons_head_only == []


def test_scan_lerobot_videos_distributions_samples_and_exclusion_interop(tmp_path: Path):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    under = sim_imaging.perturb(base, {"brightness": 0.10}, "cam_head", 0)
    flat = sim_imaging.perturb(base, {"contrast": 0.08}, "cam_head", 0)
    blur = sim_imaging.perturb(base, {"blur": 3.0}, "cam_head", 0)

    episodes = {
        "observation.images.cam_high": [
            [base] * 6,
            [over] * 6,
            [under] * 6,
            [flat] * 6,
            [blur] * 6,
        ],
        "observation.images.cam_left_wrist": [
            [base] * 6,
            [base] * 6,
            [under] * 6,
            [base] * 6,
            [base] * 6,
        ],
    }

    for suffix, inclusive in (("exclusive", False), ("inclusive", True)):
        ds = tmp_path / f"lr_{suffix}"
        _make_lerobot_video_dataset(ds, episodes, fps=10.0, inclusive_to_ts=inclusive, add_depth_feature=True)
        samples_dir = tmp_path / f"samples_{suffix}"
        rep = imaging_quality.scan_lerobot(
            ds,
            cameras="all",
            workers=2,
            video_backend="cv2",
            export_samples=samples_dir,
            samples_per_bucket=2,
        )
        assert rep["episodes"] == 5
        assert rep["cameras"] == ["observation.images.cam_high", "observation.images.cam_left_wrist"]
        assert rep["excluded_episode_indices"] == [1, 2, 3, 4]
        assert rep["clean_episodes"] == 1
        assert rep["by_reason"]["overexposed"] >= 1
        assert rep["by_reason"]["underexposed"] >= 1
        assert rep["by_reason"]["low_contrast"] >= 1
        assert rep["by_reason"]["blurry"] >= 1
        assert rep["samples_exported"] > 0
        assert (samples_dir / "manifest.json").is_file()
        assert (samples_dir / "index.html").is_file()

        # Interoperability with twitch.load_excluded_indices and combine_excluded_indices
        img_excl = tmp_path / f"imaging_excluded_{suffix}.json"
        img_excl.write_text(json.dumps(rep))
        assert twitch.load_excluded_indices(img_excl) == {1, 2, 3, 4}
        assert imaging_quality.load_excluded_indices(img_excl) == {1, 2, 3, 4}
        tw_excl = tmp_path / f"twitch_excluded_{suffix}.json"
        tw_excl.write_text(json.dumps({"excluded_episode_indices": [0, 2]}))
        assert imaging_quality.combine_excluded_indices(img_excl, tw_excl) == {0, 1, 2, 3, 4}

    # camera_mode="all" with cameras="all" & wrist_safe=False flags ONLY ep 2 (both cams underexposed)
    rep_all = imaging_quality.scan_lerobot(
        tmp_path / "lr_exclusive", cameras="all", camera_mode="all", wrist_safe=False, video_backend="cv2"
    )
    assert rep_all["excluded_episode_indices"] == [2]

    # Empty LeRobot v3 dataset produces clean 0-episode report
    empty_ds = tmp_path / "lr_empty"
    _make_lerobot_video_dataset(empty_ds, {"observation.images.cam_high": []}, fps=10.0)
    rep_empty = imaging_quality.scan_lerobot(empty_ds)
    assert rep_empty["episodes"] == 0
    assert rep_empty["imaging_episodes"] == 0
    assert rep_empty["excluded_episode_indices"] == []

    # Missing MP4 file flags decode_error without crashing the scan
    missing_ds = tmp_path / "lr_missing_video"
    _make_lerobot_video_dataset(missing_ds, {"observation.images.cam_high": [[base] * 4]}, fps=10.0)
    (missing_ds / "videos" / "observation.images.cam_high" / "chunk-000" / "file-000.mp4").unlink()
    rep_missing = imaging_quality.scan_lerobot(missing_ds, video_backend="cv2")
    assert rep_missing["excluded_episode_indices"] == [0]
    assert rep_missing["by_reason"] == {"decode_error": 1}

    # ffmpeg backend parity check when ffmpeg is available
    import shutil

    if shutil.which(imaging_quality._find_ffmpeg()):
        rep_ff = imaging_quality.scan_lerobot(tmp_path / "lr_exclusive", video_backend="ffmpeg")
        assert rep_ff["excluded_episode_indices"] == [1, 2, 3, 4]


def test_export_select_filter_imaging_and_combined_with_twitch(tmp_path: Path):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    raw = tmp_path / "seed100"
    raw.mkdir()

    base_q = {
        "accepted": True,
        "hold_frames": 2,
        "stable_frames": 2,
        "frames": 6,
        "task": "t",
        "plugin": "p",
        "acceptance_version": "v1",
        "env_cfg": "g1d",
        "physics_dt": 1 / 300,
        "fps": 30,
        "cameras": ["cam_head"],
        "state_keys": [
            "left_arm_joint_state",
            "left_ee_joint_state",
            "right_arm_joint_state",
            "right_ee_joint_state",
        ],
        "joint_names": {"left_arm_joint_state": [], "right_arm_joint_state": []},
    }

    # ep 0: overexposed detected via cached sidecar imaging dict (fast path)
    q0 = {
        **base_q,
        "planned_poses": {"obj": [[0.1, 0.0, 0.7], [1, 0, 0, 0]]},
        "imaging": {
            "cameras": {
                "cam_head": {
                    "frames_sampled": 5,
                    "luma_mean_median": 240.0,
                    "luma_std_median": 20.0,
                    "white_clip_median": 0.75,
                    "black_clip_median": 0.0,
                    "dynamic_range_median": 50.0,
                    "sharpness_median": 50.0,
                    "sharpness_norm_median": 0.05,
                }
            }
        },
    }
    (raw / "episode_000000.json").write_text(json.dumps(q0))

    # ep 1: overexposed detected from raw HDF5
    _write_raw_hdf5(
        raw / "episode_000001.hdf5",
        {"cam_head": [_encode_jpeg(over)] * 6},
        {**base_q, "planned_poses": {"obj": [[0.2, 0.0, 0.7], [1, 0, 0, 0]]}},
    )
    # ep 2: clean imaging, but twitching via sidecar motion dict
    _write_raw_hdf5(
        raw / "episode_000002.hdf5",
        {"cam_head": [_encode_jpeg(base)] * 6},
        {
            **base_q,
            "planned_poses": {"obj": [[0.3, 0.0, 0.7], [1, 0, 0, 0]]},
            "motion": {"arms": {"left_arm_joint_state": {"rev_burst_max": 8, "speed_max": 0.6, "track_err_max": 0.01}}},
        },
    )
    # ep 3: completely clean
    _write_raw_hdf5(
        raw / "episode_000003.hdf5",
        {"cam_head": [_encode_jpeg(base)] * 6},
        {**base_q, "planned_poses": {"obj": [[0.4, 0.0, 0.7], [1, 0, 0, 0]]}},
    )

    # Filter imaging only -> skips ep 0 & ep 1, keeps ep 2 & ep 3
    img_only = export.select([tmp_path], 2, filter_imaging=True)
    assert [p.name for p, _ in img_only] == ["episode_000002.hdf5", "episode_000003.hdf5"]

    # Filter both twitch AND imaging -> skips ep 0, 1, 2, keeps ep 3
    both = export.select([tmp_path], 1, filter_twitch=True, filter_imaging=True)
    assert [p.name for p, _ in both] == ["episode_000003.hdf5"]

    with pytest.raises(ValueError, match="skipped 1 twitching, 2 bad-imaging"):
        export.select([tmp_path], 2, filter_twitch=True, filter_imaging=True)


def test_qc_publish_filter_imaging_and_multi_exclude(tmp_path: Path, monkeypatch):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    ds = tmp_path / "g1d_imaging_qc_ds"
    _make_lerobot_video_dataset(
        ds,
        {"observation.images.cam_high": [[over] * 5, [base] * 5, [over] * 5, [base] * 5]},
        fps=10.0,
    )
    qualities = [
        {
            "task": "g1d_pick_anything",
            "env_cfg": "g1d",
            "layout_seed": 100,
            "layout_id": i,
            "raw": f"/nonexistent/episode_{i:06d}.hdf5",
            "accepted": True,
            "instruction": f"pick {i}",
            "frames": 5,
        }
        for i in range(4)
    ]
    (ds / "collection_quality.json").write_text(json.dumps(qualities))

    encoded_layouts: list[int] = []
    monkeypatch.setattr(
        qc_publish,
        "encode",
        lambda job: (encoded_layouts.append(job[3] if job[0] == "hdf5" else job[4]), job[1])[1],
    )

    # --filter-imaging drops ep 0 and ep 2 before sampling
    n_eps, n_runs = qc_publish.run(ds, tmp_path / "out_img", round_id="r1", workers=1, limit=2, filter_imaging=True)
    assert (n_eps, n_runs) == (2, 1)
    assert sorted(encoded_layouts) == [1, 3]

    # Multi-file --exclude via CLI (e.g., twitch_excluded.json + imaging_excluded.json)
    excl_a = tmp_path / "twitch_excluded.json"
    excl_b = tmp_path / "imaging_excluded.json"
    excl_a.write_text(json.dumps({"excluded_episode_indices": [0, 1]}))
    excl_b.write_text(json.dumps({"excluded_episode_indices": [2]}))
    encoded_layouts.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qc_publish.py",
            "--dataset",
            str(ds),
            "--out",
            str(tmp_path / "out_multi"),
            "--workers",
            "1",
            "--exclude",
            str(excl_a),
            "--exclude",
            str(excl_b),
        ],
    )
    qc_publish.main()
    assert encoded_layouts == [3]

    # Episode count mismatch raises ValueError
    (ds / "collection_quality.json").write_text(json.dumps(qualities[:2]))
    with pytest.raises(ValueError, match="Episode count mismatch"):
        qc_publish.run(ds, tmp_path / "out_mismatch", workers=1, filter_imaging=True)

    # Raw HDF5 fallback when LeRobot videos/ are absent
    raw_dir = tmp_path / "raw_fallback"
    h0 = raw_dir / "seed100" / "episode_000000.hdf5"
    h1 = raw_dir / "seed100" / "episode_000001.hdf5"
    q_h0 = {
        "task": "g1d_pick_anything",
        "env_cfg": "g1d",
        "layout_seed": 100,
        "layout_id": 0,
        "raw": str(h0),
        "accepted": True,
        "instruction": "pick 0",
        "frames": 5,
        "cameras": ["cam_head"],
    }
    q_h1 = {**q_h0, "layout_id": 1, "raw": str(h1), "instruction": "pick 1"}
    _write_raw_hdf5(h0, {"cam_head": [_encode_jpeg(over)] * 5}, q_h0)
    _write_raw_hdf5(h1, {"cam_head": [_encode_jpeg(base)] * 5}, q_h1)
    ds_h5 = tmp_path / "g1d_h5_only"
    ds_h5.mkdir()
    (ds_h5 / "collection_quality.json").write_text(json.dumps([q_h0, q_h1]))
    encoded_layouts.clear()
    n_h5, _ = qc_publish.run(ds_h5, tmp_path / "out_h5_img", workers=1, filter_imaging=True)
    assert n_h5 == 1
    assert encoded_layouts == [1]

    # Deleted MP4s on a LeRobot v3 dataset (no raw HDF5s) must be flagged as decode_error, NOT silently passed!
    ds_del_mp4 = tmp_path / "g1d_deleted_mp4"
    _make_lerobot_video_dataset(ds_del_mp4, {"observation.images.cam_high": [[base] * 5, [base] * 5]}, fps=10.0)
    (ds_del_mp4 / "videos" / "observation.images.cam_high" / "chunk-000" / "file-000.mp4").unlink()
    (ds_del_mp4 / "collection_quality.json").write_text(json.dumps(qualities[:2]))
    encoded_layouts.clear()
    n_del, _ = qc_publish.run(ds_del_mp4, tmp_path / "out_del_mp4", workers=1, filter_imaging=True)
    assert n_del == 0
    assert encoded_layouts == []


def test_audit_check_imaging_and_strict_imaging(tmp_path: Path, monkeypatch):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    ds = tmp_path / "audit_ds"
    ds.mkdir()
    (ds / "export_verification.json").write_text(json.dumps({"status": "verified", "episodes": 2, "frames": 12}))

    qualities = []
    for idx, (frame_img, x_pos) in enumerate(((base, 0.1), (over, 0.2))):
        h5_path = tmp_path / f"seed{100 + idx}" / "episode_000000.hdf5"
        q = {
            "raw": str(h5_path),
            "frames": 6,
            "fps": 30,
            "state_keys": [
                "left_arm_joint_state",
                "left_ee_joint_state",
                "right_arm_joint_state",
                "right_ee_joint_state",
            ],
            "cameras": ["cam_head"],
            "joint_names": {"left_arm_joint_state": [], "right_arm_joint_state": []},
            "plugin": "fake_audit_plugin",
            "acceptance_version": "v1",
            "layout_seed": 100 + idx,
            "layout_id": idx,
            "planned_poses": {"obj": [[x_pos, 0.0, 0.7], [1.0, 0.0, 0.0, 0.0]]},
        }
        _write_raw_hdf5(h5_path, {"cam_head": [_encode_jpeg(frame_img)] * 6}, q)
        qualities.append(q)
    (ds / "collection_quality.json").write_text(json.dumps(qualities))

    fake_plugin = SimpleNamespace(audit=lambda privileged, q: {"ok": 1})
    monkeypatch.setattr(audit.importlib, "import_module", lambda _name: fake_plugin)
    monkeypatch.setattr(audit, "plot", lambda _rows, _path: False)

    monkeypatch.setattr(sys, "argv", ["audit.py", "--dataset", str(ds), "--check-imaging"])
    audit.main()
    val_raw = json.loads((ds / "validation_raw.json").read_text())
    final_val = json.loads((ds / "final_validation.json").read_text())
    assert len(val_raw["imaging_issues"]) == 1
    assert final_val["audit"]["imaging_issues"] == 1

    monkeypatch.setattr(sys, "argv", ["audit.py", "--dataset", str(ds), "--strict-imaging"])
    with pytest.raises(SystemExit, match="1 episodes fail imaging quality checks"):
        audit.main()


def test_cli_main_lerobot_and_nullable_threshold_disable(tmp_path: Path, monkeypatch, capsys):
    base = _tabletop_scene()
    blur = sim_imaging.perturb(base, {"blur": 3.0}, "cam_head", 0)
    ds = tmp_path / "cli_ds"
    _make_lerobot_video_dataset(ds, {"observation.images.cam_high": [[base] * 5, [blur] * 5]}, fps=10.0)

    out_json = tmp_path / "img_excl.json"
    samples = tmp_path / "cli_samples"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "imaging_quality.py",
            "--lerobot",
            str(ds),
            "--out",
            str(out_json),
            "--export-samples",
            str(samples),
            "--workers",
            "1",
            "--video-backend",
            "cv2",
        ],
    )
    imaging_quality.main()
    rep = json.loads(out_json.read_text())
    assert rep["excluded_episode_indices"] == [1]
    assert (samples / "manifest.json").is_file()
    printed = json.loads(capsys.readouterr().out)
    assert printed["imaging_episodes"] == 1

    # Passing --min-sharpness none disables blur flagging
    out_disabled = tmp_path / "img_disabled.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "imaging_quality.py",
            "--lerobot",
            str(ds),
            "--out",
            str(out_disabled),
            "--min-sharpness",
            "none",
            "--workers",
            "1",
            "--video-backend",
            "cv2",
        ],
    )
    imaging_quality.main()
    rep_disabled = json.loads(out_disabled.read_text())
    assert rep_disabled["excluded_episode_indices"] == []

    # Raw CLI path + empty raw folder
    raw_dir = tmp_path / "cli_raw"
    q_raw = {"accepted": True, "frames": 5, "fps": 30, "cameras": ["cam_head"], "layout_seed": 1, "layout_id": 0}
    _write_raw_hdf5(raw_dir / "seed1" / "episode_000000.hdf5", {"cam_head": [_encode_jpeg(blur)] * 5}, q_raw)
    out_raw = tmp_path / "raw_excl.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["imaging_quality.py", "--raw", str(raw_dir), "--out", str(out_raw), "--workers", "1"],
    )
    imaging_quality.main()
    rep_raw = json.loads(out_raw.read_text())
    assert rep_raw["excluded_episode_indices"] == [0]
    assert len(rep_raw["excluded_episode_paths"]) == 1

    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    assert imaging_quality.scan_raw(empty_raw)["episodes"] == 0


def test_boundary_export_camera_mode_all_deciding_frame_and_html_escape(tmp_path: Path):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    blur = sim_imaging.perturb(base, {"blur": 3.0}, "cam_head", 0)

    # 1. Under camera_mode="all" with mixed defects (cam_high overexposed, cam_left_wrist blurry),
    # each category's flagged export MUST pick the camera that actually failed THAT category.
    ds_all = tmp_path / "ds_all"
    _make_lerobot_video_dataset(
        ds_all,
        {
            "observation.images.cam_high": [[over] * 5, [base] * 5],
            "observation.images.cam_left_wrist": [[blur] * 5, [base] * 5],
        },
        fps=10.0,
    )
    samples_all = tmp_path / "samples_all"
    rep_all = imaging_quality.scan_lerobot(
        ds_all, cameras="all", camera_mode="all", video_backend="cv2", export_samples=samples_all, workers=1
    )
    assert rep_all["excluded_episode_indices"] == [0]
    man = json.loads((samples_all / "manifest.json").read_text())
    over_flagged = man["categories"]["overexposed"]["flagged"]
    blur_flagged = man["categories"]["blurry"]["flagged"]
    assert len(over_flagged) == 1 and over_flagged[0]["camera"] == "observation.images.cam_high"
    assert over_flagged[0]["margin"] >= 0.0
    assert len(blur_flagged) == 1 and blur_flagged[0]["camera"] == "observation.images.cam_left_wrist"
    assert blur_flagged[0]["margin"] >= 0.0

    # 2. Borderline clean bucket exports the deciding (k_req-th) frame so displayed metrics match `margin`.
    ds_bc = tmp_path / "ds_bc"
    _make_lerobot_video_dataset(
        ds_bc,
        {"observation.images.cam_high": [[over, over, base, base, base], [base] * 5]},
        fps=10.0,
    )
    samples_bc = tmp_path / "samples_bc"
    rep_bc = imaging_quality.scan_lerobot(ds_bc, video_backend="cv2", export_samples=samples_bc, workers=1)
    assert rep_bc["excluded_episode_indices"] == []
    man_bc = json.loads((samples_bc / "manifest.json").read_text())
    for item in man_bc["categories"]["overexposed"]["borderline_clean"]:
        assert item["margin"] < 0.0
        assert item["metrics"]["margin"] == pytest.approx(item["margin"], abs=1e-4)
        assert item["metrics"]["white_clip_frac"] < imaging_quality.DEFAULT_MAX_WHITE_CLIP

    # 3. Camera names are HTML-escaped in index.html.
    html_text = imaging_quality._render_review_html(
        {
            "dataset": "ds<test>",
            "thresholds": {},
            "categories": {
                "overexposed": {
                    "flagged": [
                        {
                            "episode_index": 0,
                            "camera": "<img src=x onerror=alert(1)>",
                            "frame_index": 0,
                            "margin": 0.5,
                            "image": "overexposed/flagged/00.png",
                            "metrics": {
                                "margin": 0.5,
                                "luma_mean": 230.0,
                                "luma_std": 10.0,
                                "dynamic_range": 20.0,
                                "white_clip_frac": 0.8,
                                "black_clip_frac": 0.0,
                                "sharpness": 50.0,
                                "sharpness_norm": 0.05,
                            },
                        }
                    ]
                }
            },
        }
    )
    assert "<img src=x onerror=alert(1)>" not in html_text
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_text


def test_float_order_statistic_parity_and_sidecar_threshold_overrides(tmp_path: Path):
    base = _tabletop_scene()
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    m_ok = imaging_quality.frame_imaging_metrics(base)
    m_bad = imaging_quality.frame_imaging_metrics(over)

    # IEEE-754 edge case: 0.14 * 100 == 14.000000000000002; 14/100 bad frames MUST yield margin >= 0 AND flag.
    agg = imaging_quality.aggregate_camera_metrics([m_bad] * 14 + [m_ok] * 86, min_bad_frame_ratio=0.14)
    reasons = imaging_quality.imaging_reasons({"cam_head": agg}, min_bad_frame_ratio=0.14)
    assert any(imaging_quality.reason_kind(r) == "overexposed" for r in reasons)
    assert not any(imaging_quality.reason_kind(r) == "dimmed_whiteout" for r in reasons)
    assert agg["margins"]["overexposed"] >= 0.0
    assert agg["deciding_frames"]["overexposed"]["margin"] == pytest.approx(agg["margins"]["overexposed"], abs=1e-4)

    # Legacy/manual dict with bad_counts and NO bad_thresholds must NOT ignore custom threshold overrides.
    manual = {
        "frames_sampled": 5,
        "luma_mean_median": 225.0,
        "luma_std_median": 35.0,
        "white_clip_median": 0.50,
        "black_clip_median": 0.0,
        "dynamic_range_median": 90.0,
        "sharpness_median": 100.0,
        "sharpness_norm_median": 0.05,
        "bad_counts": {"overexposed": 5, "underexposed": 0, "low_contrast": 0, "blurry": 0},
    }
    assert imaging_quality.imaging_reasons({"cam_head": manual}, max_white_clip=0.90, max_luma_mean=250.0) == []

    # Compact sidecar (without bad_counts) falls back to raw HDF5 when min_bad_frame_ratio != default!
    h0 = tmp_path / "seed100" / "episode_000000.hdf5"
    q0 = {
        "accepted": True,
        "frames": 5,
        "fps": 30,
        "cameras": ["cam_head"],
        "imaging": {
            "cameras": {
                "cam_head": {
                    "frames_sampled": 5,
                    "luma_mean_median": 120.0,
                    "luma_std_median": 40.0,
                    "white_clip_median": 0.0,
                    "black_clip_median": 0.0,
                    "dynamic_range_median": 120.0,
                    "sharpness_median": 100.0,
                    "sharpness_norm_median": 0.05,
                }
            }
        },
    }
    _write_raw_hdf5(h0, {"cam_head": [_encode_jpeg(over)] + [_encode_jpeg(base)] * 4}, q0)
    reasons_exp = export._episode_imaging_reasons(h0, q0, min_bad_frame_ratio=0.2)
    assert any(imaging_quality.reason_kind(r) == "overexposed" for r in reasons_exp)


def test_validation_guards_aliases_and_missing_streams(tmp_path: Path):
    base = _tabletop_scene()

    # Prefix-independent camera alias matching
    assert imaging_quality._camera_matches_filter("observation.images.cam_high", {"observation.images.cam_head"})
    assert imaging_quality._camera_matches_filter("cam_head", {"observation.images.cam_high"})

    # Typo in cameras raises ValueError instead of silently returning 0 flagged
    ds = tmp_path / "ds_alias"
    _make_lerobot_video_dataset(ds, {"observation.images.cam_high": [[base] * 4]}, fps=10.0)
    with pytest.raises(ValueError, match="matched cameras="):
        imaging_quality.scan_lerobot(ds, cameras="cam_hed_typo", video_backend="cv2")

    # Nonexistent --raw directory raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Raw directory not found"):
        imaging_quality.scan_raw(tmp_path / "does_not_exist")

    # Missing vision group and 0-frame HDF5 stream flag decode_error (not silently clean)
    no_vis = tmp_path / "no_vision.hdf5"
    with h5py.File(no_vis, "w") as f:
        f.create_group("state")
    _, reasons_nv = imaging_quality.check_hdf5_episode(no_vis, {"frames": 5, "cameras": ["cam_head"]})
    assert len(reasons_nv) == 1 and imaging_quality.reason_kind(reasons_nv[0]) == "decode_error"

    zero_h5 = tmp_path / "zero_frames.hdf5"
    dt = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(zero_h5, "w") as f:
        f.create_dataset("vision/cam_head/colors", shape=(0,), dtype=dt)
    _, reasons_z = imaging_quality.check_hdf5_episode(zero_h5, {"frames": 5, "cameras": ["cam_head"]})
    assert len(reasons_z) == 1 and imaging_quality.reason_kind(reasons_z[0]) == "decode_error"

    # Missing video link (chunk_index=None) in LeRobot meta/episodes flags decode_error
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds_null = tmp_path / "ds_null_link"
    _make_lerobot_video_dataset(ds_null, {"observation.images.cam_high": [[base] * 4]}, fps=10.0)
    ep_pq = ds_null / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0], type=pa.int64()),
                "length": pa.array([4], type=pa.int64()),
                "videos/observation.images.cam_high/chunk_index": pa.array([None], type=pa.int64()),
                "videos/observation.images.cam_high/file_index": pa.array([None], type=pa.int64()),
                "videos/observation.images.cam_high/from_timestamp": pa.array([None], type=pa.float64()),
                "videos/observation.images.cam_high/to_timestamp": pa.array([None], type=pa.float64()),
            }
        ),
        ep_pq,
    )
    rep_null = imaging_quality.scan_lerobot(ds_null, video_backend="cv2")
    assert rep_null["excluded_episode_indices"] == [0]
    assert rep_null["by_reason"] == {"decode_error": 1}

    # Invalid negative / boolean inputs raise ValueError
    with pytest.raises(ValueError, match="frames_per_episode"):
        imaging_quality.sample_frame_indices(10, -1)
    with pytest.raises(ValueError, match="workers"):
        imaging_quality.scan_lerobot(ds, workers=0, video_backend="cv2")
    with pytest.raises(ValueError, match="top_k"):
        imaging_quality.scan_lerobot(ds, top_k=-1, video_backend="cv2")
    with pytest.raises(ValueError, match="Boolean"):
        imaging_quality.combine_excluded_indices([True])
    bad_bool_json = tmp_path / "bad_bool.json"
    bad_bool_json.write_text(json.dumps({"excluded_episode_indices": [False]}))
    with pytest.raises(ValueError, match="Boolean"):
        imaging_quality.load_excluded_indices(bad_bool_json)


def test_pyav_backend_auto_fallback_and_seek_resilience(tmp_path: Path, monkeypatch):
    from fractions import Fraction
    import importlib.util
    import types

    base = _tabletop_scene(64, 64)
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    ds = tmp_path / "ds_pyav"
    _make_lerobot_video_dataset(ds, {"observation.images.cam_high": [[base] * 30, [over] * 30]}, fps=30.0)
    vpath = ds / "videos" / "observation.images.cam_high" / "chunk-000" / "file-000.mp4"

    class _FakeFrame:
        def __init__(self, pts: int, rgb: np.ndarray):
            self.pts = pts
            self._rgb = rgb

        def to_ndarray(self, format: str = "rgb24") -> np.ndarray:
            assert format == "rgb24"
            return self._rgb

    class _FakeStream:
        def __init__(self):
            self.time_base = Fraction(1, 30)
            self.thread_type = None

    class _FakeContainer:
        def __init__(self, frames, *, fail_open: bool = False, fail_seek: bool = False):
            self._frames = frames
            self._fail_open = fail_open
            self._fail_seek = fail_seek
            self.streams = types.SimpleNamespace(video=[_FakeStream()])

        def __enter__(self):
            if self._fail_open:
                raise RuntimeError("simulated pyav open failure")
            return self

        def __exit__(self, *args):
            return False

        def seek(self, ts, stream=None, backward=True):
            if self._fail_seek:
                raise RuntimeError("simulated pyav seek failure")

        def decode(self, stream):
            yield from self._frames

    fake_frames = [_FakeFrame(i, base if i < 30 else over) for i in range(60)]
    fake_av = types.ModuleType("av")
    fake_av.open = lambda _p: _FakeContainer(fake_frames)
    monkeypatch.setitem(sys.modules, "av", fake_av)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: object() if name == "av" else orig_find_spec(name, *a, **kw),
    )

    # 1. Direct PyAV scan
    rep_av = imaging_quality.scan_lerobot(ds, video_backend="av", workers=1)
    assert rep_av["excluded_episode_indices"] == [1]
    assert rep_av["by_reason"]["overexposed"] == 1

    # 2. video_backend="auto" falls back cleanly to cv2/ffmpeg when PyAV raises
    fake_av.open = lambda _p: _FakeContainer(fake_frames, fail_open=True)
    rep_auto = imaging_quality.scan_lerobot(ds, video_backend="auto", workers=1)
    assert rep_auto["excluded_episode_indices"] == [1]
    assert "decode_error" not in rep_auto["by_reason"]

    # 3. _extract_lerobot_frame survives container.seek() failure by falling back to sequential decode
    fake_av.open = lambda _p: _FakeContainer(fake_frames, fail_seek=True)
    extracted = imaging_quality._extract_lerobot_frame(vpath, 1.0, 15, 30.0, video_backend="av")
    assert extracted is not None
    assert imaging_quality.frame_imaging_metrics(extracted)["white_clip_frac"] >= 0.80


def test_svtav1_truncation_detected_and_backend_parity(tmp_path: Path):
    import shutil
    import subprocess

    ffmpeg = imaging_quality._find_ffmpeg()
    if not shutil.which(ffmpeg):
        pytest.skip("ffmpeg not installed")
    enc = subprocess.run([ffmpeg, "-encoders"], capture_output=True, text=True, check=False).stdout
    if "libsvtav1" not in enc:
        pytest.skip("libsvtav1 encoder unavailable")

    base = _tabletop_scene(120, 160)
    blur_noisy = sim_imaging.perturb(base, {"blur": 2.5, "noise": 0.04, "seed": 7}, "cam_head", 0)

    def _encode_av1(path: Path, frames: list[np.ndarray], fps: int = 30) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libsvtav1",
            "-preset",
            "8",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0

    ds = tmp_path / "ds_av1"
    _make_lerobot_video_dataset(ds, {"observation.images.cam_high": [[base] * 30, [blur_noisy] * 30]}, fps=30.0)
    vpath = ds / "videos" / "observation.images.cam_high" / "chunk-000" / "file-000.mp4"
    _encode_av1(vpath, [base] * 30 + [blur_noisy] * 30, fps=30)

    rep_ff = imaging_quality.scan_lerobot(ds, video_backend="ffmpeg", workers=1)
    assert rep_ff["excluded_episode_indices"] == [1]
    assert rep_ff["by_reason"]["blurry"] == 1

    rep_cv2 = imaging_quality.scan_lerobot(ds, video_backend="cv2", workers=1)
    assert rep_cv2["excluded_episode_indices"] == [1]

    # Truncated SVT-AV1 MP4 (40 frames instead of 60 -> ep 1 misses 3 of 5 sampled frames) MUST flag decode_error!
    _encode_av1(vpath, [base] * 30 + [base] * 10, fps=30)
    rep_trunc = imaging_quality.scan_lerobot(ds, video_backend="ffmpeg", workers=1)
    assert rep_trunc["excluded_episode_indices"] == [1]
    assert rep_trunc["by_reason"] == {"decode_error": 1}


def test_compound_whiteout_standard_vs_conservative_and_matte_white_desk_no_fp():
    # 1. Clean bright matte white laminate desk (e.g. g1d_shenzhen_lab):
    # w250=0.58, roi_w250=0.65, y_mean=225, y_std=55 -> MUST PASS BOTH standard and conservative!
    matte_desk = {
        "luma_mean": 225.0,
        "luma_std": 55.0,
        "luma_p99": 255.0,
        "dynamic_range": 190.0,
        "white_clip_frac": 0.58,
        "roi_white_clip_frac": 0.65,
        "ceil_clip_6": 0.58,
        "sobel_mean": 22.0,
        "black_clip_frac": 0.0,
        "sharpness": 350.0,
        "sharpness_norm": 0.12,
    }
    assert not any(imaging_quality.frame_defect_flags(matte_desk, preset="standard").values())
    assert not any(imaging_quality.frame_defect_flags(matte_desk, preset="conservative").values())
    assert imaging_quality._defect_margin(matte_desk, "overexposed", preset="standard") < 0.0

    # 2. Standard tabletop whiteout (clause A: w250 >= 0.65 & roi_w250 >= 0.75 & y_mean >= 235)
    # -> flagged by standard, clean under conservative!
    tabletop_wo = {**matte_desk, "white_clip_frac": 0.70, "roi_white_clip_frac": 0.80, "luma_mean": 238.0}
    assert imaging_quality.frame_defect_flags(tabletop_wo, preset="standard")["overexposed"] is True
    assert imaging_quality._defect_margin(tabletop_wo, "overexposed", preset="standard") >= 0.0
    assert imaging_quality.frame_defect_flags(tabletop_wo, preset="conservative")["overexposed"] is False
    assert imaging_quality._defect_margin(tabletop_wo, "overexposed", preset="conservative") < 0.0

    # 3. Standard flat washed-out white (clause B: w250 >= 0.55 & y_mean >= 245 & y_std <= 25)
    # -> flagged by standard, clean under conservative!
    flat_bright = {
        **matte_desk,
        "white_clip_frac": 0.60,
        "roi_white_clip_frac": 0.60,
        "luma_mean": 246.0,
        "luma_std": 20.0,
    }
    assert imaging_quality.frame_defect_flags(flat_bright, preset="standard")["overexposed"] is True
    assert imaging_quality.frame_defect_flags(flat_bright, preset="conservative")["overexposed"] is False

    # 4. Blind whiteout (w250 >= 0.80 & y_mean >= 242) -> flagged by BOTH standard and conservative!
    blind_wo = {**matte_desk, "white_clip_frac": 0.82, "roi_white_clip_frac": 0.70, "luma_mean": 244.0}
    assert imaging_quality.frame_defect_flags(blind_wo, preset="standard")["overexposed"] is True
    assert imaging_quality.frame_defect_flags(blind_wo, preset="conservative")["overexposed"] is True

    # 5. Extreme whiteout (w250 >= 0.90) -> flagged by BOTH even with lower y_mean!
    extreme_wo = {**matte_desk, "white_clip_frac": 0.91, "roi_white_clip_frac": 0.91, "luma_mean": 232.0}
    assert imaging_quality.frame_defect_flags(extreme_wo, preset="standard")["overexposed"] is True
    assert imaging_quality.frame_defect_flags(extreme_wo, preset="conservative")["overexposed"] is True

    # 6. Unknown preset raises ValueError
    with pytest.raises(ValueError, match="Unknown imaging preset"):
        imaging_quality.resolve_thresholds(preset="bogus")


def test_dimmed_whiteout_detection_standard_vs_conservative_and_uint8_percentiles():
    # Exact parity of fast uint8 bincount percentiles vs numpy.percentile across edge cases
    rng = np.random.default_rng(42)
    for arr in (
        np.zeros((32, 32), dtype=np.uint8),
        np.full((32, 32), 255, dtype=np.uint8),
        rng.integers(0, 256, size=(120, 160), dtype=np.uint8),
    ):
        fast = imaging_quality._uint8_percentiles(arr, (5.0, 50.0, 95.0, 99.0))
        fast_disp = imaging_quality._fast_percentiles(arr, (5.0, 50.0, 95.0, 99.0))
        ref = tuple(float(x) for x in np.percentile(arr, (5.0, 50.0, 95.0, 99.0)))
        assert fast == pytest.approx(ref, abs=1e-9)
        assert fast_disp == fast

    # Bit-exact parity of O(N) partition _diag_noise_sigma vs np.median on even and odd shapes
    for shape in ((120, 160), (119, 159), (2, 2), (3, 3)):
        gray = rng.uniform(0.0, 255.0, size=shape).astype(np.float32)
        diag = (gray[:-1, :-1] - gray[:-1, 1:] - gray[1:, :-1] + gray[1:, 1:]) * 0.5
        ref_sigma = float(np.median(np.abs(diag)) / imaging_quality._MAD_GAUSS_SCALE)
        assert imaging_quality._diag_noise_sigma(gray) == ref_sigma

    # All-zero frame has zero uint8 underflow in ceil_clip_6
    m_zero = imaging_quality.frame_imaging_metrics(np.zeros((32, 32, 3), dtype=np.uint8))
    assert m_zero["ceil_clip_6"] == 1.0
    assert imaging_quality.frame_defect_flags(m_zero)["dimmed_whiteout"] is False  # p99=0 < 180

    # Simulate Isaac Sim clipping to 255 BEFORE imaging.perturb() multiplies by brightness=0.82
    base = _tabletop_scene(120, 160)
    pre_clipped = np.clip(base.astype(np.float32) * 5.0, 0.0, 255.0).astype(np.uint8)
    dimmed = sim_imaging.perturb(pre_clipped, {"brightness": 0.82}, "cam_head", 0)
    m_dim = imaging_quality.frame_imaging_metrics(dimmed)
    assert m_dim["white_clip_frac"] == 0.0  # missed by w250!
    assert m_dim["luma_p99"] >= 180.0
    assert m_dim["ceil_clip_6"] >= 0.80
    assert m_dim["sobel_mean"] <= 7.0
    flags_dim = imaging_quality.frame_defect_flags(m_dim, preset="standard")
    assert flags_dim["overexposed"] is False
    assert flags_dim["dimmed_whiteout"] is True
    assert imaging_quality._defect_margin(m_dim, "dimmed_whiteout", preset="standard") >= 0.0

    # Standard vs Conservative dimmed_whiteout boundary:
    # ceil_clip_6=0.82, y_std=14.0, sobel=6.5 -> flagged by standard, clean under conservative!
    border_dim = {
        "luma_mean": 195.0,
        "luma_std": 14.0,
        "luma_p99": 202.0,
        "dynamic_range": 30.0,
        "white_clip_frac": 0.0,
        "roi_white_clip_frac": 0.0,
        "ceil_clip_6": 0.82,
        "sobel_mean": 6.5,
        "black_clip_frac": 0.0,
        "sharpness": 80.0,
        "sharpness_norm": 0.4,
    }
    assert imaging_quality.frame_defect_flags(border_dim, preset="standard")["dimmed_whiteout"] is True
    assert imaging_quality.frame_defect_flags(border_dim, preset="conservative")["dimmed_whiteout"] is False

    # Textured bright-grey frame (high sobel=15) MUST NOT trigger dimmed_whiteout
    textured_grey = {**border_dim, "ceil_clip_6": 0.90, "luma_std": 11.0, "sobel_mean": 15.0}
    assert imaging_quality.frame_defect_flags(textured_grey, preset="standard")["dimmed_whiteout"] is False
    # Disabling dimmed_whiteout clears border_dim
    assert (
        imaging_quality.frame_defect_flags(border_dim, preset="standard", dimmed_min_ceil_clip=None)["dimmed_whiteout"]
        is False
    )


def test_wrist_safe_defaults_and_camera_selection(tmp_path: Path):
    base = _tabletop_scene()
    dark = sim_imaging.perturb(base, {"brightness": 0.08}, "cam_left_wrist", 0)
    flat = sim_imaging.perturb(base, {"contrast": 0.06}, "cam_left_wrist", 0)
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_left_wrist", 0)
    blur = sim_imaging.perturb(base, {"blur": 3.0}, "cam_left_wrist", 0)

    # Dataset where cam_high is clean, while wrist has drawer-dark (ep 0), close-up flat (ep 1),
    # whiteout (ep 2), and severe blur (ep 3).
    ds = tmp_path / "ds_wrist"
    _make_lerobot_video_dataset(
        ds,
        {
            "observation.images.cam_high": [[base] * 5, [base] * 5, [base] * 5, [base] * 5],
            "observation.images.cam_left_wrist": [[dark] * 5, [flat] * 5, [over] * 5, [blur] * 5],
        },
        fps=10.0,
    )

    # 1. Default cameras=None selects ONLY cam_high -> 0 flagged, wrist videos not even scanned!
    rep_default = imaging_quality.scan_lerobot(ds, video_backend="cv2", workers=1)
    assert rep_default["cameras"] == ["observation.images.cam_high"]
    assert rep_default["excluded_episode_indices"] == []

    # 2. cameras="all" with default wrist_safe=True ignores wrist underexposed (ep 0) & low_contrast (ep 1),
    #    while still catching wrist overexposed (ep 2) & blurry (ep 3)!
    rep_all_safe = imaging_quality.scan_lerobot(ds, cameras="all", video_backend="cv2", workers=1)
    assert rep_all_safe["cameras"] == ["observation.images.cam_high", "observation.images.cam_left_wrist"]
    assert rep_all_safe["excluded_episode_indices"] == [2, 3]

    # 3. cameras="all" with wrist_safe=False flags ALL 4 wrist defects (ep 0, 1, 2, 3)!
    rep_all_strict = imaging_quality.scan_lerobot(ds, cameras="all", wrist_safe=False, video_backend="cv2", workers=1)
    assert rep_all_strict["excluded_episode_indices"] == [0, 1, 2, 3]

    # 4. Dataset without cam_high/cam_head falls back to non-wrist RGB camera cleanly
    ds_custom = tmp_path / "ds_front"
    _make_lerobot_video_dataset(ds_custom, {"observation.images.cam_front": [[base] * 4, [over] * 4]}, fps=10.0)
    rep_front = imaging_quality.scan_lerobot(ds_custom, video_backend="cv2", workers=1)
    assert rep_front["cameras"] == ["observation.images.cam_front"]
    assert rep_front["excluded_episode_indices"] == [1]


def test_parquet_prefilter_skips_clean_and_preserves_recall(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = _tabletop_scene(120, 160)
    whiteout = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    # Clipped grey dimmed-whiteout plateau (209) with a small dark object silhouette (~8% of frame)
    dimmed = np.full((120, 160, 3), 209, dtype=np.uint8)
    dimmed[45:75, 55:105, :] = 165
    blackout = sim_imaging.perturb(base, {"brightness": 0.08}, "cam_head", 0)

    ds = tmp_path / "ds_prefilter"
    (ds / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    vkey = "observation.images.cam_high"
    (ds / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 10.0,
                "total_episodes": 4,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {vkey: {"dtype": "video", "shape": [3, 120, 160]}},
            }
        )
    )

    # Put clean ep 0 in file-000.mp4 (then leave file-000.mp4 absent to prove pre-filter never opens it!),
    # and bad eps 1 (whiteout), 2 (dimmed_whiteout), 3 (blackout) in separate MP4s so mp4v P-frames don't bleed.
    _write_mp4(ds / "videos" / vkey / "chunk-000" / "file-001.mp4", [whiteout] * 5, fps=10.0)
    _write_mp4(ds / "videos" / vkey / "chunk-000" / "file-002.mp4", [dimmed] * 5, fps=10.0)
    _write_mp4(ds / "videos" / vkey / "chunk-000" / "file-003.mp4", [blackout] * 5, fps=10.0)

    def _rgb_stat(val: float) -> list[list[list[float]]]:
        return [[[val]], [[val]], [[val]]]

    table = pa.table(
        {
            "episode_index": [0, 1, 2, 3],
            "length": [5, 5, 5, 5],
            f"videos/{vkey}/chunk_index": [0, 0, 0, 0],
            f"videos/{vkey}/file_index": [0, 1, 2, 3],
            f"videos/{vkey}/from_timestamp": [0.0, 0.0, 0.0, 0.0],
            f"videos/{vkey}/to_timestamp": [0.5, 0.5, 0.5, 0.5],
            # ep 0: clean; ep 1: q90>=0.94; ep 2: dimmed (q90<0.94, mean>=0.70, q99-q10<=0.15); ep 3: dark (q50<=0.10)
            f"stats/{vkey}/mean": [_rgb_stat(0.50), _rgb_stat(0.96), _rgb_stat(0.79), _rgb_stat(0.05)],
            f"stats/{vkey}/q10": [_rgb_stat(0.20), _rgb_stat(0.85), _rgb_stat(0.74), _rgb_stat(0.01)],
            f"stats/{vkey}/q50": [_rgb_stat(0.48), _rgb_stat(0.98), _rgb_stat(0.81), _rgb_stat(0.04)],
            f"stats/{vkey}/q90": [_rgb_stat(0.78), _rgb_stat(0.99), _rgb_stat(0.82), _rgb_stat(0.08)],
            f"stats/{vkey}/q99": [_rgb_stat(0.88), _rgb_stat(1.00), _rgb_stat(0.83), _rgb_stat(0.12)],
        }
    )
    pq.write_table(table, ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    rep = imaging_quality.scan_lerobot(ds, parquet_prefilter=True, video_backend="cv2", workers=1)
    assert rep["prefilter"]["enabled"] is True
    assert rep["prefilter"]["episodes_total"] == 4
    assert rep["prefilter"]["episodes_candidates"] == 3
    assert rep["prefilter"]["episodes_skipped"] == 1
    assert rep["excluded_episode_indices"] == [1, 2, 3]
    assert rep["by_reason"]["overexposed"] == 1
    assert rep["by_reason"]["dimmed_whiteout"] == 1
    assert rep["by_reason"]["underexposed"] == 1
    assert "decode_error" not in rep["by_reason"]

    # Without pre-filter, missing file-000.mp4 IS noticed and flagged as decode_error
    rep_full = imaging_quality.scan_lerobot(ds, parquet_prefilter=False, video_backend="cv2", workers=1)
    assert rep_full["excluded_episode_indices"] == [0, 1, 2, 3]
    assert rep_full["by_reason"]["decode_error"] == 1

    # Missing stats columns in parquet fall back conservatively to decoding (never silently skip)
    ds_no_stats = tmp_path / "ds_no_stats"
    _make_lerobot_video_dataset(ds_no_stats, {vkey: [[base] * 5, [whiteout] * 5]}, fps=10.0)
    rep_ns = imaging_quality.scan_lerobot(ds_no_stats, parquet_prefilter=True, video_backend="cv2", workers=1)
    assert rep_ns["prefilter"]["episodes_candidates"] == 2
    assert rep_ns["excluded_episode_indices"] == [1]


def test_openwam_excluded_episodes_interop_merge_cli_preset_and_qc_publish_autoload(tmp_path: Path, monkeypatch):
    # 1. OpenWAM meta/excluded_episodes.json read/write/merge semantics
    openwam_path = tmp_path / "meta" / "excluded_episodes.json"
    openwam_path.parent.mkdir(parents=True)
    # Initial legacy flat OpenWAM file (no "sources" key)
    openwam_path.write_text(json.dumps({"episode_indices": [1, 5]}))
    assert imaging_quality.load_excluded_indices(openwam_path) == {1, 5}
    assert twitch.load_excluded_indices(openwam_path) == {1, 5}

    # Merge twitch + standard imaging -> preserves legacy [1, 5] under "existing", adds twitch [2] & imaging [5, 7, 9]
    m1 = imaging_quality.write_excluded_episodes_manifest(
        openwam_path,
        {"twitch": [2], "imaging_quality": {"episode_indices": [5, 7, 9], "preset": "standard"}},
    )
    assert m1["episode_indices"] == [1, 2, 5, 7, 9]
    assert m1["total_excluded"] == 5
    assert m1["sources"]["existing"]["episode_indices"] == [1, 5]
    assert m1["sources"]["twitch"]["episode_indices"] == [2]

    # Re-run imaging with conservative preset ([9] only): replaces imaging_quality cleanly without leaving stale 7!
    m2 = imaging_quality.write_excluded_episodes_manifest(
        openwam_path,
        {"imaging_quality": {"episode_indices": [9], "preset": "conservative"}},
    )
    assert m2["episode_indices"] == [1, 2, 5, 9]
    assert m2["sources"]["imaging_quality"]["preset"] == "conservative"
    assert m2["sources"]["twitch"]["episode_indices"] == [2]

    # Pre-export raw-path twitch_excluded.json raises clear ValueError
    raw_tw = tmp_path / "raw_twitch.json"
    raw_tw.write_text(json.dumps({"dropped": 1, "kept": 5, "records": [{"episode": "s1/ep0", "reasons": ["x"]}]}))
    with pytest.raises(ValueError, match="Unrecognized.*raw-path"):
        imaging_quality.load_excluded_indices(raw_tw)

    # 2. CLI --preset conservative + --excluded-manifest + --merge-exclude propagates conservative thresholds
    base = _tabletop_scene(120, 160)
    # Frame with blur=2.2 has sharpness around 10-14 (flagged by standard min_sharpness=15, clean by conservative=8)
    # Use dimmed_whiteout or overexposed frame that differs between standard and conservative:
    # Construct frame with w250=0.83, y_mean=230 (standard max_white_clip=0.80 flags it; conservative requires
    # w250>=0.80 & y_mean>=242 OR w250>=0.90, so conservative keeps it clean!)
    std_only = np.full((120, 160, 3), 255, dtype=np.uint8)
    std_only[:20, :, :] = 100  # 1/6 = 16.7% dark -> w250 = 0.833, y_mean = 229.2
    ds_cli = tmp_path / "ds_preset"
    _make_lerobot_video_dataset(ds_cli, {"observation.images.cam_high": [[base] * 5, [std_only] * 5]}, fps=10.0)

    out_std = tmp_path / "std.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "imaging_quality.py",
            "--lerobot",
            str(ds_cli),
            "--out",
            str(out_std),
            "--workers",
            "1",
            "--video-backend",
            "cv2",
        ],
    )
    imaging_quality.main()
    assert json.loads(out_std.read_text())["excluded_episode_indices"] == [1]

    out_cons = tmp_path / "cons.json"
    manifest_out = ds_cli / "meta" / "excluded_episodes.json"
    extra_tw = tmp_path / "extra_twitch.json"
    extra_tw.write_text(json.dumps({"excluded_episode_indices": [0]}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "imaging_quality.py",
            "--lerobot",
            str(ds_cli),
            "--preset",
            "conservative",
            "--out",
            str(out_cons),
            "--excluded-manifest",
            str(manifest_out),
            "--merge-exclude",
            str(extra_tw),
            "--workers",
            "1",
            "--video-backend",
            "cv2",
        ],
    )
    imaging_quality.main()
    rep_cons = json.loads(out_cons.read_text())
    assert rep_cons["thresholds"]["preset"] == "conservative"
    assert rep_cons["thresholds"]["max_white_clip"] == 0.90
    assert rep_cons["excluded_episode_indices"] == []
    man_written = json.loads(manifest_out.read_text())
    assert man_written["episode_indices"] == [0]
    assert man_written["sources"]["imaging_quality"]["episode_indices"] == []
    assert man_written["sources"]["extra_twitch"]["episode_indices"] == [0]

    # 3. qc_publish.run auto-loads <dataset>/meta/excluded_episodes.json (and respects use_dataset_excluded=False)
    qualities = [
        {
            "task": "g1d_pick_anything",
            "env_cfg": "g1d",
            "layout_seed": 100,
            "layout_id": i,
            "raw": f"/nonexistent/ep_{i}.hdf5",
            "accepted": True,
            "instruction": f"pick {i}",
            "frames": 5,
        }
        for i in range(2)
    ]
    (ds_cli / "collection_quality.json").write_text(json.dumps(qualities))
    encoded: list[int] = []
    monkeypatch.setattr(qc_publish, "encode", lambda job: (encoded.append(job[4]), job[1])[1])

    # Auto-load drops ep 0 from meta/excluded_episodes.json -> only ep 1 encoded
    n_auto, _ = qc_publish.run(ds_cli, tmp_path / "qc_auto", workers=1)
    assert n_auto == 1
    assert encoded == [1]

    # Opt-out (--no-dataset-excluded / use_dataset_excluded=False) keeps both ep 0 and ep 1
    encoded.clear()
    n_no_auto, _ = qc_publish.run(ds_cli, tmp_path / "qc_no_auto", workers=1, use_dataset_excluded=False)
    assert n_no_auto == 2
    assert sorted(encoded) == [0, 1]


def test_regression_fixes_manifest_merge_dimmed_gap_sidecar_parity_pts_and_wrist_prefilter(tmp_path: Path, monkeypatch):
    from fractions import Fraction
    import importlib.util
    import types

    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1. write_excluded_episodes_manifest must NOT clobber existing["existing"] when new orphan top-level indices exist
    man_path = tmp_path / "meta" / "excluded_episodes.json"
    man_path.parent.mkdir(parents=True)
    man_path.write_text(
        json.dumps(
            {
                "dataset": "my_ds",
                "episode_indices": [1, 5, 99],
                "sources": {
                    "existing": {"count": 2, "episode_indices": [1, 5]},
                    "manual": {"excluded": [10]},
                },
            }
        )
    )
    merged = imaging_quality.write_excluded_episodes_manifest(man_path, {"imaging_quality": [7]})
    assert merged["episode_indices"] == [1, 5, 7, 10, 99]
    assert merged["sources"]["existing"]["episode_indices"] == [1, 5, 99]
    assert merged["sources"]["manual"]["episode_indices"] == [10]
    assert merged["dataset"] == "my_ds"

    # Reject float & negative episode indices, and reject --merge-exclude without --excluded-manifest
    bad_float = tmp_path / "bad_float.json"
    bad_float.write_text(json.dumps({"episode_indices": [1.5]}))
    with pytest.raises(ValueError, match="Float"):
        imaging_quality.load_excluded_indices(bad_float)
    bad_neg = tmp_path / "bad_neg.json"
    bad_neg.write_text(json.dumps({"episode_indices": [-1]}))
    with pytest.raises(ValueError, match="Negative"):
        imaging_quality.load_excluded_indices(bad_neg)

    monkeypatch.setattr(
        sys,
        "argv",
        ["imaging_quality.py", "--raw", str(tmp_path), "--merge-exclude", str(man_path)],
    )
    with pytest.raises(SystemExit) as exc_info:
        imaging_quality.main()
    assert exc_info.value.code == 2

    # 2. Near-250 dimmed plateau (0.50 <= w250 < 0.65, y_mean=240) must NOT fall through crack between
    #    overexposed and dimmed_whiteout; ordinary RGB=255 whiteout must NOT double-count as dimmed_whiteout.
    near_250_dimmed = {
        "luma_mean": 240.0,
        "luma_std": 12.0,
        "luma_p99": 250.0,
        "dynamic_range": 20.0,
        "white_clip_frac": 0.55,
        "roi_white_clip_frac": 0.55,
        "ceil_clip_6": 0.90,
        "sobel_mean": 4.0,
        "black_clip_frac": 0.0,
        "sharpness": 50.0,
        "sharpness_norm": 0.2,
    }
    flags_near = imaging_quality.frame_defect_flags(near_250_dimmed, preset="standard")
    assert flags_near["overexposed"] is False
    assert flags_near["dimmed_whiteout"] is True
    assert imaging_quality._defect_margin(near_250_dimmed, "dimmed_whiteout", preset="standard") >= 0.0

    pure_white = {
        **near_250_dimmed,
        "luma_mean": 255.0,
        "luma_std": 0.0,
        "luma_p99": 255.0,
        "white_clip_frac": 1.0,
        "roi_white_clip_frac": 1.0,
        "ceil_clip_6": 1.0,
        "sobel_mean": 0.0,
    }
    flags_pw = imaging_quality.frame_defect_flags(pure_white, preset="standard")
    assert flags_pw["overexposed"] is True
    assert flags_pw["dimmed_whiteout"] is False
    assert imaging_quality._defect_margin(pure_white, "dimmed_whiteout", preset="standard") < 0.0

    # 3. Sidecar fast-path parity with check_hdf5_episode:
    #    (a) Legacy compact sidecar (missing ceil_clip_6 / bad_thresholds) MUST fall back to HDF5 and catch dimmed!
    base = _tabletop_scene(120, 160)
    dimmed = np.full((120, 160, 3), 209, dtype=np.uint8)
    dimmed[45:75, 55:105, :] = 165
    blur = sim_imaging.perturb(base, {"blur": 3.0}, "cam_head", 0)
    h_dim = tmp_path / "seed100" / "episode_000000.hdf5"
    q_legacy = {
        "accepted": True,
        "frames": 5,
        "fps": 30,
        "cameras": ["cam_head"],
        "imaging": {
            "cameras": {
                "cam_head": {
                    "frames_sampled": 5,
                    "luma_mean_median": 205.0,
                    "luma_std_median": 12.0,
                    "white_clip_median": 0.0,
                    "black_clip_median": 0.0,
                    "dynamic_range_median": 20.0,
                    "sharpness_median": 100.0,
                    "sharpness_norm_median": 0.05,
                }
            }
        },
    }
    _write_raw_hdf5(h_dim, {"cam_head": [_encode_jpeg(dimmed)] * 5}, q_legacy)
    assert imaging_quality.sidecar_supports_query(q_legacy["imaging"], has_hdf5=True) is False
    reasons_legacy = export._episode_imaging_reasons(h_dim, q_legacy)
    assert any(imaging_quality.reason_kind(r) == "dimmed_whiteout" for r in reasons_legacy)

    #    (b) Multi-camera sidecar with clean cam_head + blurry cam_left_wrist: default cameras=None checks ONLY cam_head
    clean_agg = imaging_quality.aggregate_camera_metrics([imaging_quality.frame_imaging_metrics(base)] * 5)
    blur_agg = imaging_quality.aggregate_camera_metrics([imaging_quality.frame_imaging_metrics(blur)] * 5)
    q_multi = {
        "accepted": True,
        "frames": 5,
        "fps": 30,
        "cameras": ["cam_head", "cam_left_wrist"],
        "imaging": {"cameras": {"cam_head": clean_agg, "cam_left_wrist": blur_agg}},
    }
    nonexistent_h5 = tmp_path / "does_not_exist.hdf5"
    assert export._episode_imaging_reasons(nonexistent_h5, q_multi, cameras=None) == []
    assert any(
        imaging_quality.reason_kind(r) == "blurry"
        for r in export._episode_imaging_reasons(nonexistent_h5, q_multi, cameras="all")
    )

    # 4. PyAV stream with frame.pts=None falls back to sequential decode (no false decode_error)
    over = sim_imaging.perturb(base, {"brightness": 6.0}, "cam_head", 0)
    ds_pts = tmp_path / "ds_nopts"
    _make_lerobot_video_dataset(ds_pts, {"observation.images.cam_high": [[base] * 30, [over] * 30]}, fps=30.0)

    class _NoPtsFrame:
        def __init__(self, rgb: np.ndarray):
            self.pts = None
            self._rgb = rgb

        def to_ndarray(self, format: str = "rgb24") -> np.ndarray:
            return self._rgb

    class _NoPtsStream:
        time_base = Fraction(1, 30)
        thread_type = None

    class _NoPtsContainer:
        def __init__(self, frames):
            self._frames = frames
            self.streams = types.SimpleNamespace(video=[_NoPtsStream()])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def seek(self, ts, stream=None, backward=True):
            pass

        def decode(self, stream):
            yield from self._frames

    nopts_frames = [_NoPtsFrame(base if i < 30 else over) for i in range(60)]
    fake_av = types.ModuleType("av")
    fake_av.open = lambda _p: _NoPtsContainer(nopts_frames)
    monkeypatch.setitem(sys.modules, "av", fake_av)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: object() if name == "av" else orig_find_spec(name, *a, **kw),
    )
    rep_nopts = imaging_quality.scan_lerobot(ds_pts, video_backend="av", workers=1)
    assert rep_nopts["excluded_episode_indices"] == [1]
    assert rep_nopts["by_reason"].get("overexposed") == 1
    assert "decode_error" not in rep_nopts["by_reason"]

    # 5. Multi-camera parquet_prefilter + wrist_safe + camera_mode="all" / "any":
    #    Dark wrist camera (q50<=0.10) is NOT decoded under wrist_safe=True (missing wrist MP4 stays untouched!).
    ds_wpf = tmp_path / "ds_wrist_prefilter"
    (ds_wpf / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    v_high = "observation.images.cam_high"
    v_wrist = "observation.images.cam_left_wrist"
    (ds_wpf / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 10.0,
                "total_episodes": 2,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {
                    v_high: {"dtype": "video", "shape": [3, 120, 160]},
                    v_wrist: {"dtype": "video", "shape": [3, 120, 160]},
                },
            }
        )
    )
    dark = sim_imaging.perturb(base, {"brightness": 0.08}, "cam_left_wrist", 0)
    # ep 0: cam_high clean, wrist dark (wrist MP4 omitted for file-000 to prove wrist_safe skips decoding it!)
    # ep 1: cam_high whiteout, wrist dark (both MP4s present in file-001)
    _write_mp4(ds_wpf / "videos" / v_high / "chunk-000" / "file-001.mp4", [over] * 5, fps=10.0)
    _write_mp4(ds_wpf / "videos" / v_wrist / "chunk-000" / "file-001.mp4", [dark] * 5, fps=10.0)

    def _rgb_s(v: float) -> list[list[list[float]]]:
        return [[[v]], [[v]], [[v]]]

    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "length": [5, 5],
                f"videos/{v_high}/chunk_index": [0, 0],
                f"videos/{v_high}/file_index": [0, 1],
                f"videos/{v_high}/from_timestamp": [0.0, 0.0],
                f"videos/{v_high}/to_timestamp": [0.5, 0.5],
                f"videos/{v_wrist}/chunk_index": [0, 0],
                f"videos/{v_wrist}/file_index": [0, 1],
                f"videos/{v_wrist}/from_timestamp": [0.0, 0.0],
                f"videos/{v_wrist}/to_timestamp": [0.5, 0.5],
                f"stats/{v_high}/mean": [_rgb_s(0.50), _rgb_s(0.96)],
                f"stats/{v_high}/q10": [_rgb_s(0.20), _rgb_s(0.85)],
                f"stats/{v_high}/q50": [_rgb_s(0.48), _rgb_s(0.98)],
                f"stats/{v_high}/q90": [_rgb_s(0.78), _rgb_s(0.99)],
                f"stats/{v_high}/q99": [_rgb_s(0.88), _rgb_s(1.00)],
                f"stats/{v_wrist}/mean": [_rgb_s(0.05), _rgb_s(0.05)],
                f"stats/{v_wrist}/q10": [_rgb_s(0.01), _rgb_s(0.01)],
                f"stats/{v_wrist}/q50": [_rgb_s(0.04), _rgb_s(0.04)],
                f"stats/{v_wrist}/q90": [_rgb_s(0.08), _rgb_s(0.08)],
                f"stats/{v_wrist}/q99": [_rgb_s(0.12), _rgb_s(0.12)],
            }
        ),
        ds_wpf / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )

    # Under cameras="all", wrist_safe=True, camera_mode="any": ep 0 is completely skipped (0 decode_error!), ep 1 flags!
    rep_any = imaging_quality.scan_lerobot(
        ds_wpf,
        cameras="all",
        camera_mode="any",
        wrist_safe=True,
        parquet_prefilter=True,
        video_backend="cv2",
        workers=1,
    )
    assert rep_any["excluded_episode_indices"] == [1]
    assert rep_any["by_reason"].get("overexposed") == 1
    assert "decode_error" not in rep_any["by_reason"]

    # Under cameras="all", wrist_safe=True, camera_mode="all": wrist is skipped as clean -> NEITHER episode fails "all"!
    rep_all_safe = imaging_quality.scan_lerobot(
        ds_wpf,
        cameras="all",
        camera_mode="all",
        wrist_safe=True,
        parquet_prefilter=True,
        video_backend="cv2",
        workers=1,
    )
    assert rep_all_safe["excluded_episode_indices"] == []

    # Under cameras="all", wrist_safe=False, camera_mode="all": ep 1 fails both (cam_high overexposed + wrist dark)!
    rep_all_strict = imaging_quality.scan_lerobot(
        ds_wpf,
        cameras="all",
        camera_mode="all",
        wrist_safe=False,
        parquet_prefilter=True,
        video_backend="cv2",
        workers=1,
    )
    assert rep_all_strict["excluded_episode_indices"] == [1]
    assert rep_all_strict["by_reason"].get("overexposed") == 1
    assert rep_all_strict["by_reason"].get("underexposed") == 1
    assert "decode_error" not in rep_all_strict["by_reason"]
