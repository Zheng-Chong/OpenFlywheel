"""Pure-CPU unit tests for `scripts/objects/check_object.py` cold-start warm-up and texture readiness."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_object as co  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.now += float(dt)


class FakeSim:
    def __init__(self, on_render=None) -> None:
        self.renders = 0
        self._on_render = on_render

    def render(self) -> None:
        self.renders += 1
        if self._on_render is not None:
            self._on_render(self.renders)


class FakeSoloCamera:
    """Simulates Isaac Sim RTX camera whose texture streams in asynchronously after cold-start renders/time."""

    def __init__(self, frame_fn) -> None:
        self.initialized = False
        self.clipping: tuple[float, float] | None = None
        self.poses: list[tuple[np.ndarray, np.ndarray, str]] = []
        self._frame_fn = frame_fn

    def initialize(self) -> None:
        self.initialized = True

    def set_clipping_range(self, near: float, far: float) -> None:
        self.clipping = (near, far)

    def set_world_pose(self, position, orientation, camera_axes="world") -> None:
        self.poses.append((np.asarray(position, dtype=float), np.asarray(orientation, dtype=float), camera_axes))

    def get_rgba(self):
        return self._frame_fn(self)


def _solid_rgba(rgb: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> np.ndarray:
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    arr[:, :, 0] = rgb[0]
    arr[:, :, 1] = rgb[1]
    arr[:, :, 2] = rgb[2]
    arr[:, :, 3] = 255
    return arr


def test_importable_on_cpu_and_parser_flags():
    parser = co.build_parser()
    ns = parser.parse_args(["Assets/Object/RoboDojo/Rigid/obja_banana/00000", "--image-dir", "/tmp/out"])
    assert ns.dirs == ["Assets/Object/RoboDojo/Rigid/obja_banana/00000"]
    assert ns.image_dir == "/tmp/out"
    assert ns.seconds == 3.0
    assert ns.white_background is False


def test_warmup_preposes_first_view_and_waits_for_streaming_color_transition(tmp_path: Path):
    """Cold start: first 0.5s renders black/gray untextured fallback, then streams in yellow texture."""
    clock = FakeClock()
    sim = FakeSim()

    def frame_fn(cam: FakeSoloCamera):
        # Must already be posed onto view 0 during warm-up.
        assert len(cam.poses) >= 1
        if clock.now < 0.2:
            return _solid_rgba((0, 0, 0))  # blank uninitialized buffer
        if clock.now < 0.55:
            return _solid_rgba((67, 67, 66))  # untextured glossy-black fallback
        return _solid_rgba((217, 208, 76))  # streamed yellow banana texture

    cam = FakeSoloCamera(frame_fn)
    eye0 = np.array([0.82, -0.25, 0.5])
    centre0 = np.array([0.0, 0.0, 0.05])
    out0 = tmp_path / "Rigid" / "obja_banana" / "00000" / "preview" / "sim.png"

    res = co._render_solo_views(
        sim,
        cam,
        [(eye0, centre0, out0)],
        warmup_frames=10,
        settle_frames=8,
        min_wait_s=0.6,
        max_wait_s=5.0,
        probe_frames=3,
        max_extra_rounds=6,
        sleep_s=0.1,
        diff_threshold=1.5,
        required_stable=2,
        sleep_fn=clock.sleep,
        clock_fn=clock.monotonic,
    )

    assert cam.initialized is True
    assert cam.clipping == (0.001, 100.0)
    assert res["saved"] == 1
    assert res["missing"] == 0
    assert res["warmup"]["stable"] is True
    # Camera must be posed to view 0 during warmup BEFORE the capture pass.
    assert np.allclose(cam.poses[0][0], eye0)
    assert len(cam.poses) >= 2
    saved_rgb = np.asarray(Image.open(out0))
    assert tuple(int(v) for v in saved_rgb[0, 0]) == (217, 208, 76)


def test_warmup_waits_for_stage_loading_status_before_stabilizing():
    clock = FakeClock()
    sim = FakeSim()

    def loading_status():
        if clock.now < 0.5:
            return ("loading textures", 2, 5)
        return ("", 5, 5)

    cam = FakeSoloCamera(lambda _c: _solid_rgba((180, 120, 90)))
    stats = co._warmup_solo_camera(
        sim,
        cam,
        np.array([1.0, 0.0, 0.5]),
        np.array([0.0, 0.0, 0.0]),
        warmup_frames=5,
        min_wait_s=0.1,
        max_wait_s=3.0,
        probe_frames=2,
        sleep_s=0.1,
        required_stable=2,
        loading_status_fn=loading_status,
        sleep_fn=clock.sleep,
        clock_fn=clock.monotonic,
    )

    assert stats["stable"] is True
    assert clock.now >= 0.6


def test_capture_solo_view_waits_for_late_texture_pop_in_on_subsequent_object(tmp_path: Path):
    """Even on k=1, if a newly framed object's texture pops in during stability probing, capture waits for it."""
    clock = FakeClock()
    sim = FakeSim()
    view_state = {"k1_calls": 0}

    eye0 = np.array([0.82, -0.25, 0.5])
    centre0 = np.array([0.0, 0.0, 0.05])
    eye1 = np.array([0.82, 0.35, 0.5])
    centre1 = np.array([0.0, 0.6, 0.05])

    def frame_fn(cam: FakeSoloCamera):
        pos = cam.poses[-1][0]
        if np.allclose(pos, eye0):
            return _solid_rgba((217, 208, 76))
        view_state["k1_calls"] += 1
        # Initial read on k=1 is untextured dark gray, then texture streams in over the next two probes.
        if view_state["k1_calls"] == 1:
            return _solid_rgba((44, 44, 44))
        if view_state["k1_calls"] == 2:
            return _solid_rgba((140, 80, 140))
        return _solid_rgba((225, 114, 224))

    cam = FakeSoloCamera(frame_fn)
    out0 = tmp_path / "Rigid" / "obja_banana" / "00000" / "preview" / "sim.png"
    out1 = tmp_path / "Rigid" / "obja_alarm_clock" / "00036" / "preview" / "sim.png"

    res = co._render_solo_views(
        sim,
        cam,
        [(eye0, centre0, out0), (eye1, centre1, out1)],
        warmup_frames=4,
        settle_frames=4,
        min_wait_s=0.2,
        max_wait_s=3.0,
        probe_frames=2,
        max_extra_rounds=6,
        sleep_s=0.05,
        diff_threshold=1.5,
        required_stable=2,
        sleep_fn=clock.sleep,
        clock_fn=clock.monotonic,
    )

    assert res["saved"] == 2
    assert tuple(int(v) for v in np.asarray(Image.open(out0))[0, 0]) == (217, 208, 76)
    assert tuple(int(v) for v in np.asarray(Image.open(out1))[0, 0]) == (225, 114, 224)


def test_warmup_respects_max_wait_timeout_when_frame_never_stabilizes():
    clock = FakeClock()
    sim = FakeSim()
    counter = {"n": 0}

    def noisy_frame(_cam):
        counter["n"] += 1
        v = 30 if counter["n"] % 2 else 220
        return _solid_rgba((v, v, v))

    cam = FakeSoloCamera(noisy_frame)
    stats = co._warmup_solo_camera(
        sim,
        cam,
        np.array([1.0, 0.0, 0.5]),
        np.array([0.0, 0.0, 0.0]),
        warmup_frames=2,
        min_wait_s=0.1,
        max_wait_s=0.5,
        probe_frames=1,
        sleep_s=0.1,
        required_stable=2,
        sleep_fn=clock.sleep,
        clock_fn=clock.monotonic,
    )
    assert stats["stable"] is False
    assert stats["elapsed_s"] >= 0.5


def test_render_solo_views_handles_empty_list_and_missing_rgba(tmp_path: Path):
    clock = FakeClock()
    sim = FakeSim()
    cam = FakeSoloCamera(lambda _c: None)

    empty_res = co._render_solo_views(sim, cam, [], sleep_fn=clock.sleep, clock_fn=clock.monotonic)
    assert empty_res == {"warmup": None, "saved": 0, "missing": 0}
    assert cam.initialized is False

    out0 = tmp_path / "Rigid" / "obja_banana" / "00000" / "preview" / "sim.png"
    miss_res = co._render_solo_views(
        sim,
        cam,
        [(np.array([1.0, 0.0, 0.5]), np.array([0.0, 0.0, 0.0]), out0)],
        warmup_frames=1,
        settle_frames=1,
        min_wait_s=0.05,
        max_wait_s=0.15,
        probe_frames=1,
        max_extra_rounds=1,
        sleep_s=0.05,
        sleep_fn=clock.sleep,
        clock_fn=clock.monotonic,
    )
    assert miss_res["saved"] == 0
    assert miss_res["missing"] == 1
    assert not out0.exists()
