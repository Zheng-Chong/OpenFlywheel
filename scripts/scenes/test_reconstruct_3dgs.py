"""Unit tests for reusable Video -> COLMAP -> 3DGS -> BEV/Mesh prior helpers."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruct_3dgs import (
    _clip_id_from_image_name,
    _clip_id_from_stem,
    _compute_adaptive_z_slices,
    _compute_tight_bounds,
    _estimate_gravity_and_manhattan,
    _filter_gaussians_for_bev,
    _fit_plane_ransac,
    _render_dense_point_floorplan,
    build_parser,
    parse_clip_fps_overrides,
    parse_clip_windows,
    parse_ref_filter,
    stage_extract,
    stage_sfm,
)


def test_parse_clip_fps_overrides():
    assert parse_clip_fps_overrides("") == {}
    assert parse_clip_fps_overrides("0003=1.2, 0004=2.5") == {"0003": 1.2, "0004": 2.5}


def test_fit_plane_ransac_horizontal_with_outliers():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-5, 5, size=(400, 2))
    z = np.full((400, 1), 1.25) + rng.normal(0, 0.002, size=(400, 1))
    outliers = rng.uniform(-5, 5, size=(40, 3))
    pts = np.vstack([np.hstack([xy, z]), outliers])
    n, d, inliers = _fit_plane_ransac(pts, n_iters=200, thresh=0.02)
    assert abs(abs(n[2]) - 1.0) < 1e-2
    assert inliers[:400].mean() > 0.95
    assert abs((-d / n[2]) - 1.25) < 0.02


def test_estimate_gravity_and_manhattan_recovers_scale_and_axes():
    rng = np.random.default_rng(42)
    # Construct a synthetic metric room (20x12x4 m) rotated by 23 deg in yaw & tilted 8 deg, scaled by 0.25
    floor_xy = rng.uniform([-10, -6], [10, 6], size=(2000, 2))
    floor = np.column_stack([floor_xy, np.zeros(len(floor_xy))])
    # Four vertical walls
    w1 = np.column_stack([rng.uniform(-10, 10, 1000), np.full(1000, -6.0), rng.uniform(0.5, 3.0, 1000)])
    w2 = np.column_stack([rng.uniform(-10, 10, 1000), np.full(1000, 6.0), rng.uniform(0.5, 3.0, 1000)])
    w3 = np.column_stack([np.full(1000, -10.0), rng.uniform(-6, 6, 1000), rng.uniform(0.5, 3.0, 1000)])
    w4 = np.column_stack([np.full(1000, 10.0), rng.uniform(-6, 6, 1000), rng.uniform(0.5, 3.0, 1000)])
    pts_gt = np.vstack([floor, w1, w2, w3, w4])
    cams_gt = np.column_stack([rng.uniform(-6, 6, 50), rng.uniform(-4, 4, 50), np.full(50, 1.48)])
    ups_gt = np.tile([0.0, 0.0, 1.0], (50, 1))

    yaw = math.radians(23.0)
    tilt = math.radians(8.0)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    R_dist = Rx @ Rz
    s_raw = 0.25

    pts_raw = (pts_gt @ R_dist.T) * s_raw + np.array([3.0, -2.0, 1.0])
    cams_raw = (cams_gt @ R_dist.T) * s_raw + np.array([3.0, -2.0, 1.0])
    ups_raw = ups_gt @ R_dist.T

    sim3 = _estimate_gravity_and_manhattan(pts_raw, cams_raw, ups_raw, cam_height_m=1.48)
    assert abs(sim3["scale"] - (1.0 / s_raw)) < 0.15

    R = np.array(sim3["R"])
    t = np.array(sim3["t"])
    cams_al = (cams_raw @ R.T) * sim3["scale"] + t
    assert abs(np.median(cams_al[:, 2]) - 1.48) < 0.08


def test_estimate_gravity_and_manhattan_scale_override_preserves_floor_and_xy_origin():
    rng = np.random.default_rng(7)
    floor = np.column_stack([rng.uniform(-4, 4, 800), rng.uniform(-3, 3, 800), np.full(800, 2.0)])
    walls = np.column_stack([np.full(400, 4.0), rng.uniform(-3, 3, 400), rng.uniform(2.5, 4.0, 400)])
    pts_raw = np.vstack([floor, walls])
    cams_raw = np.column_stack([rng.uniform(-2, 2, 30), rng.uniform(-1, 1, 30), np.full(30, 3.0)])
    ups_raw = np.tile([0.0, 0.0, 1.0], (30, 1))

    sim3 = _estimate_gravity_and_manhattan(pts_raw, cams_raw, ups_raw, cam_height_m=1.48, scale_override=5.0)
    assert sim3["scale"] == 5.0
    R = np.array(sim3["R"])
    t = np.array(sim3["t"])
    floor_al = (floor @ R.T) * sim3["scale"] + t
    cams_al = (cams_raw @ R.T) * sim3["scale"] + t
    assert abs(np.median(floor_al[:, 2])) < 0.05
    assert abs(np.median(cams_al[:, 0])) < 1e-6
    assert abs(np.median(cams_al[:, 1])) < 1e-6


def test_clip_id_extraction_and_collision_disambiguation():
    seen: set[str] = set()
    c1 = _clip_id_from_stem("DJI_20261128093551_0001_D", seen)
    c2 = _clip_id_from_stem("DJI_20261129093551_0001_D", seen)
    c3 = _clip_id_from_stem("walk_floor_1", seen)
    c4 = _clip_id_from_stem("walk_floor_2", seen)
    assert c1 == "0001"
    assert c2 == "DJI_20261129093551_0001_D"
    assert c3 == "walk_floor_1"
    assert c4 == "walk_floor_2"
    assert _clip_id_from_image_name("0001_0005.jpg") == "0001"
    assert _clip_id_from_image_name("walk_floor_1_0005.jpg") == "walk_floor_1"
    assert _clip_id_from_image_name("walk_floor_2_0005.jpg") == "walk_floor_2"
    assert _clip_id_from_image_name("ref_0001_0021.jpg") == "ref"


def test_stage_sfm_reuse_returns_early(tmp_path, monkeypatch):
    sfm_dir = tmp_path / "sfm"
    sparse_dir = sfm_dir / "sparse"
    (sparse_dir / "0").mkdir(parents=True)
    (sfm_dir / "sfm_summary.json").write_text("[]", encoding="utf-8")

    # Stub pycolmap with no methods so any attempt to re-run SfM would fail
    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(__version__="stub"))
    args = build_parser().parse_args(["sfm", "--work-dir", str(tmp_path), "--reuse-sfm"])
    out = stage_sfm(args)
    assert out == sparse_dir.resolve()


def test_stage_sfm_reuse_recovers_missing_summary(tmp_path, monkeypatch):
    sfm_dir = tmp_path / "sfm"
    sparse0 = sfm_dir / "sparse" / "0"
    sparse0.mkdir(parents=True)
    (sparse0 / "images.bin").write_bytes(b"stub")

    fake_cam = types.SimpleNamespace(model="OPENCV", width=1600, height=900, params=[775.0, 775.0, 800.0, 450.0])
    fake_im = types.SimpleNamespace(name="ref_0001_0021.jpg")
    fake_rec = types.SimpleNamespace(images={1: fake_im}, points3D={1: object()}, cameras={1: fake_cam})
    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(Reconstruction=lambda _p: fake_rec))

    args = build_parser().parse_args(["sfm", "--work-dir", str(tmp_path), "--reuse-sfm"])
    out = stage_sfm(args)
    assert out == (sfm_dir / "sparse").resolve()
    summary = __import__("json").loads((sfm_dir / "sfm_summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1
    assert summary[0]["model_id"] == 0
    assert summary[0]["refs"] == ["ref_0001_0021.jpg"]


def test_fit_plane_ransac_respects_normal_prior():
    rng = np.random.default_rng(11)
    # Dominant vertical wall (1000 pts) + smaller horizontal floor (200 pts)
    wall = np.column_stack([np.full(1000, 3.0), rng.uniform(-5, 5, 1000), rng.uniform(0, 4, 1000)])
    floor = np.column_stack([rng.uniform(-2, 2, 200), rng.uniform(-2, 2, 200), np.full(200, 0.5)])
    pts = np.vstack([wall, floor])
    n, d, inliers = _fit_plane_ransac(pts, n_iters=400, thresh=0.02, normal_prior=np.array([0.0, 0.0, 1.0]))
    assert abs(abs(n[2]) - 1.0) < 1e-2
    assert abs((-d / n[2]) - 0.5) < 0.02
    assert inliers[1000:].mean() > 0.95


def test_adaptive_z_slices_single_floor_2f_only_model():
    # A 2F-only COLMAP model has its own aligned floor at z=0 and cameras around z=1.48 m.
    rng = np.random.default_rng(101)
    cam_z = rng.normal(1.48, 0.08, size=120)
    slices = _compute_adaptive_z_slices(cam_z, cam_height_m=1.48)
    names = [s[0] for s in slices]
    assert names == ["bev_floor_full", "bev_floor_walls", "bev_floor_objects"]
    by_name = {nm: (lo, hi) for nm, lo, hi in slices}
    assert -0.35 <= by_name["bev_floor_full"][0] <= -0.05
    assert 3.2 <= by_name["bev_floor_full"][1] <= 3.6
    assert 0.85 <= by_name["bev_floor_walls"][0] <= 1.15
    assert 2.45 <= by_name["bev_floor_walls"][1] <= 2.75
    # Must NOT produce hardcoded upper-story slices in empty air above z=4.6
    assert all(hi < 4.0 for _, _, hi in slices)


def test_adaptive_z_slices_two_story_model():
    rng = np.random.default_rng(102)
    cam_z = np.concatenate([rng.normal(1.48, 0.06, size=100), rng.normal(5.88, 0.06, size=80)])
    slices = _compute_adaptive_z_slices(cam_z, cam_height_m=1.48)
    by_name = {nm: (lo, hi) for nm, lo, hi in slices}
    assert {"bev_1f_full", "bev_1f_walls", "bev_1f_cars", "bev_2f_full", "bev_2f_walls", "bev_2f_objects"} <= set(
        by_name
    )
    assert abs(by_name["bev_1f_walls"][0] - 1.0) < 0.1
    assert abs(by_name["bev_2f_walls"][0] - 5.4) < 0.1
    assert abs(by_name["bev_2f_walls"][1] - 7.0) < 0.1


def test_filter_gaussians_for_bev_drops_floaters_and_outliers():
    means = np.array(
        [
            [0.0, 0.0, 1.5],  # good
            [1.0, 2.0, 2.0],  # oversized scale
            [1.0, 1.0, 1.5],  # low opacity floater
            [50.0, 0.0, 1.5],  # out of XY bounds
            [0.0, 0.0, 12.0],  # out of Z bounds
        ],
        dtype=np.float64,
    )
    scales = np.array(
        [
            [0.05, 0.05, 0.01],
            [0.35, 0.05, 0.02],
            [0.04, 0.04, 0.04],
            [0.05, 0.05, 0.05],
            [0.05, 0.05, 0.05],
        ],
        dtype=np.float64,
    )
    opacities = np.array([0.92, 0.95, 0.35, 0.99, 0.99], dtype=np.float64)
    mask = _filter_gaussians_for_bev(
        means, scales, opacities, bounds_xyz=(-10.0, 10.0, -10.0, 10.0, -0.5, 8.0), max_scale=0.25, min_opacity=0.70
    )
    assert mask.tolist() == [True, False, False, False, False]


def test_tight_bounds_and_dense_floorplan():
    cams = np.array([[-5.0, -4.0, 1.5], [5.0, 4.0, 1.5], [0.0, 0.0, 1.5]])
    b = _compute_tight_bounds(cams, sfm_pts_al=None, margin_xy=3.0)
    assert b[0] <= -8.0 and b[1] >= 8.0 and b[2] <= -7.0 and b[3] >= 7.0
    pts = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 1.6], [1.0, 1.0, 1.8]] * 5, dtype=np.float64)
    cols = np.full_like(pts, 0.8)
    rgb, dens = _render_dense_point_floorplan(pts, cols, 1.0, 2.5, (-5.0, 5.0, -5.0, 5.0), width=400)
    assert rgb.shape == (400, 400, 3)
    assert dens.shape == (400, 400, 3)
    assert rgb.max() > 150 and dens.max() > 150


def test_parse_clip_windows_and_ref_filter():
    assert parse_clip_windows("") == {}
    win = parse_clip_windows("0004:8.5-32.6@3.5:6,0004:0-8.5@10:4.0,0001:10-20")
    assert win["0004"] == [(0.0, 8.5, 10.0, 4.0), (8.5, 32.6, 3.5, 6.0)]
    assert win["0001"] == [(10.0, 20.0, None, None)]

    import pytest

    with pytest.raises(ValueError):
        parse_clip_windows("0001:20-10")
    with pytest.raises(ValueError):
        parse_clip_windows("bad_window")

    assert parse_ref_filter("") is None
    assert parse_ref_filter("0001_0021, ref_0007_0009.jpg") == {"0001_0021", "0007_0009"}


def test_stage_extract_window_filtering_and_ref_selection(tmp_path, monkeypatch):
    import json

    from PIL import Image

    vid_dir = tmp_path / "videos"
    ref_dir = tmp_path / "refs"
    work_dir = tmp_path / "work"
    vid_dir.mkdir()
    ref_dir.mkdir()
    (vid_dir / "DJI_20261128_0001_D.MP4").write_bytes(b"stub")
    (vid_dir / "DJI_20261128_0002_D.MP4").write_bytes(b"stub")
    for stem in ("0001_0021", "0001_0045", "0004_0005"):
        Image.new("RGB", (64, 36), (120, 140, 160)).save(ref_dir / f"{stem}.jpg")

    # Build a fake cv2 module that exposes deterministic sharp frames for 0001 (10s @ 10fps = 100 frames)
    rng = np.random.default_rng(3)
    pattern = rng.integers(0, 255, size=(36, 64, 3), dtype=np.uint8)

    class FakeCap:
        def __init__(self, path):
            self.path = Path(path)
            self.pos = 0
            self.n_frames = 100

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == 5:  # CAP_PROP_FPS
                return 10.0
            if prop == 7:  # CAP_PROP_FRAME_COUNT
                return float(self.n_frames)
            return 0.0

        def set(self, prop, val):
            if prop == 1:  # CAP_PROP_POS_FRAMES
                self.pos = int(val)

        def read(self):
            if self.pos >= self.n_frames:
                return False, None
            self.pos += 1
            return True, pattern.copy()

        def release(self):
            pass

    class FakeLap:
        def __init__(self, val):
            self._v = val

        def var(self):
            return self._v

    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_POS_FRAMES=1,
        INTER_AREA=3,
        COLOR_BGR2GRAY=6,
        IMWRITE_JPEG_QUALITY=1,
        VideoCapture=FakeCap,
        resize=lambda img, sz, interpolation=None: np.asarray(Image.fromarray(img).resize(sz)),
        cvtColor=lambda img, code: img.mean(axis=2).astype(np.uint8),
        Laplacian=lambda gray, dtype: FakeLap(50.0),
        CV_64F=6,
        imwrite=lambda p, img, params=None: Image.fromarray(img).save(p),
        imread=lambda p: np.asarray(Image.open(p).convert("RGB")),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    args = build_parser().parse_args(
        [
            "extract",
            "--work-dir",
            str(work_dir),
            "--videos",
            str(vid_dir / "*.MP4"),
            "--reference-dir",
            str(ref_dir),
            "--size",
            "64x36",
            "--clip-windows",
            "0001:2.0-5.0@2.0:10.0",
            "--refs",
            "0001_0021,0004_0005",
        ]
    )
    stage_extract(args)
    manifest = json.loads((work_dir / "extract_manifest.json").read_text(encoding="utf-8"))
    files = [r["file"] for r in manifest["records"]]
    assert all(not f.startswith("0002_") for f in files)
    video_recs = [r for r in manifest["records"] if r["clip"] == "0001"]
    assert len(video_recs) == 6  # 3.0s * 2.0fps
    assert all(20 <= r["frame"] < 50 for r in video_recs)
    ref_files = sorted(r["file"] for r in manifest["records"] if r["clip"] == "ref")
    assert ref_files == ["ref_0001_0021.jpg", "ref_0004_0005.jpg"]


def test_sfm_parser_accepts_zone_flags():
    args = build_parser().parse_args(
        [
            "sfm",
            "--work-dir",
            "/tmp/w",
            "--camera-params",
            "774.9,773.8,800,450,0.006,-0.001,0,0",
            "--lock-intrinsics",
            "--abs-pose-min-inliers",
            "12",
        ]
    )
    assert args.lock_intrinsics is True
    assert args.abs_pose_min_inliers == 12
    assert "774.9" in args.camera_params
