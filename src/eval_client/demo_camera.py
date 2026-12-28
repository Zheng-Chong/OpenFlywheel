"""Third-person RTX cameras recorded during an episode, for demo films (any scene with a views.json).

`--camera NAME[,NAME...]` on src/eval_client/main.py (so also on scripts/g1d/scripted_demo.py and every expert that
runs through it) adds one camera per name, at that view of the Room's `real2sim/scenes/<scene>/views.json` (or an
inline view `eye=x,y,z;target=x,y,z[;fov=deg]`, scene frame). Each camera is rendered with the env's RTX settings at
every observation, which is one frame per 30 Hz action for the G1-D configs, and streamed next to the episode's
robot-camera videos as `episode_<n>_demo_<name>_<success|fail>.mp4` (`--camera_size`, default 1920x1080, 30 fps).
`--camera_pip cam_head` also writes `..._demo_<name>_pip_<tag>.mp4` with that robot camera inset in a corner.

A view is {"eye": [x, y, z], "target": [x, y, z], "fov": horizontal degrees} in the scene frame (views.json "room"
names the Room it belongs to; the layout's Room position maps it into the env). Optional: "track": a robot body the
camera keeps looking at (target becomes that body + "track_offset"), "follow": true to also carry the eye along with
the body's displacement since the first frame (a mobile robot driving through the store).
Only env 0 is recorded.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENES_DIR = ROOT / "real2sim" / "scenes"
FOCAL = 16.0  # mm; the aperture follows from the fov
PIP_WIDTH, PIP_MARGIN, PIP_BORDER = 0.28, 28, 3  # inset width as a share of the frame, px
TRACK_SMOOTH = 0.12  # share of the way the tracked point moves per frame (no jitter from the body's sway)
WARMUP_RENDERS = 600  # the first camera waits for shaders and textures (~20 s)


def scene_views(room):
    """The named views of the scene whose views.json belongs to Room `room` ({} if none)."""
    for path in sorted(SCENES_DIR.glob("*/views.json")):
        data = json.loads(path.read_text())
        if data.get("room") == room:
            return data["views"]
    return {}


def parse_specs(specs, views):
    """[(name, view)] of --camera values: view names (comma-separated) or inline eye=..;target=..[;fov=..] views."""
    out = []
    for spec in specs:
        parts = [spec] if "=" in spec else [s for s in spec.split(",") if s.strip()]
        for part in parts:
            part = part.strip()
            if "=" not in part:
                if part not in views:
                    raise ValueError(f"unknown camera view {part!r}; this scene has: {', '.join(sorted(views))}")
                out.append((part, dict(views[part])))
                continue
            view = {"fov": 60.0}
            for item in part.split(";"):
                key, value = (s.strip() for s in item.split("=", 1))
                nums = [float(v) for v in value.split(",")]
                view[key] = nums if len(nums) > 1 else nums[0]
            missing = {"eye", "target"} - set(view)
            if missing:
                raise ValueError(f"inline camera view {part!r} lacks {', '.join(sorted(missing))}")
            out.append((f"view{len(out)}", view))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"camera views repeat: {names}")
    return out


def look_quat(eye, target):
    """(w, x, y, z) of an Isaac "world"-axes camera (+X forward, +Z up) at `eye` looking at `target`."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross([0.0, 0.0, 1.0], f)
    left /= np.linalg.norm(left)
    m = np.stack([f, left, np.cross(f, left)], axis=1)
    w = math.sqrt(max(1e-12, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])


def inset(frame, small, width_share=PIP_WIDTH, margin=PIP_MARGIN, border=PIP_BORDER):
    """`frame` with `small` scaled to `width_share` of its width in the bottom right corner, in a white border."""
    from PIL import Image

    h, w = frame.shape[:2]
    sw = int(w * width_share)
    sh = int(round(sw * small.shape[0] / small.shape[1]))
    small = np.asarray(Image.fromarray(np.ascontiguousarray(small[:, :, :3])).resize((sw, sh), Image.BILINEAR))
    out = frame.copy()
    y1, x1 = h - margin, w - margin
    out[y1 - sh - border : y1 + border, x1 - sw - border : x1 + border] = 255
    out[y1 - sh : y1, x1 - sw : x1] = small
    return out


def _np(value):
    return np.asarray(value.detach().cpu() if hasattr(value, "detach") else value, dtype=float)


class DemoCameras:
    """The --camera views of one eval env, created on the first frame (the layout's Room is known by then)."""

    def __init__(self, env, specs, size="1920x1080", pip=""):
        self.env = env
        self.specs = list(specs)
        self.width, self.height = (int(v) for v in size.lower().split("x"))
        self.pip = pip
        self.cameras = None  # [(name, view, Camera)]
        self.track = {}

    def _setup(self):
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        room = (self.env.scene_manager.config.get("env0") or {}).get("Room") or {}
        self.offset = np.asarray(room.get("default_pos", (0.0, 0.0, 0.0)), float)
        self.origin = _np(self.env.scene_manager.env_origins[0])[:3]
        views = parse_specs(self.specs, scene_views(room.get("default")))
        self.cameras = []
        for name, view in views:
            cam = Camera(prim_path=f"/World/DemoCameras/{name}", resolution=(self.width, self.height))
            cam.initialize()
            usd = UsdGeom.Camera(cam.prim)
            aperture = 2 * FOCAL * math.tan(math.radians(float(view["fov"])) / 2)
            usd.GetFocalLengthAttr().Set(FOCAL)
            usd.GetHorizontalApertureAttr().Set(float(aperture))
            usd.GetVerticalApertureAttr().Set(float(aperture * self.height / self.width))
            usd.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
            self.cameras.append((name, view, cam))
            self._place(name, view, cam)
            print(
                f"[demo_camera] {name}: eye {view['eye']} target {view['target']} fov {view['fov']}"
                f" ({self.width}x{self.height})",
                flush=True,
            )
        for _ in range(WARMUP_RENDERS):
            if all(np.ndim(c.get_rgba()) == 3 for *_, c in self.cameras):
                break
            self.env.render()

    def _body(self, name):
        rm = self.env.robot_manager
        key = rm.robot_key[0]
        return _np(key.data.body_link_pose_w[0, key.body_names.index(name)])[:3] - self.origin

    def _place(self, name, view, cam):
        eye = np.asarray(view["eye"], float) + self.offset
        target = np.asarray(view["target"], float) + self.offset
        if view.get("track"):
            body = self._body(view["track"])
            first, last = self.track.get(name, (body, body))
            last = last + TRACK_SMOOTH * (body - last)
            self.track[name] = (first, last)
            target = last + np.asarray(view.get("track_offset", (0.0, 0.0, 0.0)), float)
            if view.get("follow"):
                eye = eye + (last - first)
        elif name in self.track:
            return
        else:
            self.track[name] = None
        cam.set_world_pose(self.origin + eye, look_quat(eye, target), camera_axes="world")

    def reset(self):
        self.cameras = None
        self.track = {}

    def frames(self, vision):
        """{video key: RGB frame} of the demo cameras now, plus their insets of the `pip` robot camera."""
        if self.cameras is None:
            self._setup()
        head = (vision or {}).get(self.pip, {}).get("color") if self.pip else None
        out = {}
        for name, view, cam in self.cameras:
            self._place(name, view, cam)
            rgba = cam.get_rgba()
            if np.ndim(rgba) != 3 or rgba.shape[0] != self.height:
                continue
            rgb = np.ascontiguousarray(rgba[:, :, :3])
            out[f"demo_{name}"] = rgb
            if head is not None and np.ndim(head) == 3:
                out[f"demo_{name}_pip"] = inset(rgb, head)
        return out
