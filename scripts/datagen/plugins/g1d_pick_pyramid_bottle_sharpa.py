"""Datagen plugin for `g1d_pick_pyramid_bottle` (G1-D Sharpa Wave W01 SE 61D / 66D-state 63D-action mobile WB).

Picks one full clear PET water bottle with silver metallic cap (`Rigid/plastic_bottle_silver_cap/00000`) from a
1+2+3 tabletop pyramid by its silver cap from above with ZERO disturbance to the other 5 bottles, lifts it cleanly
out of the pyramid, and firmly grasps its body with the other hand.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from env.environment.isaaclab_compat import pose_wxyz  # noqa: E402
from scripts.datagen import dexhand_policy  # noqa: E402
from scripts.dexhands import pyramid_bottle_sharpa as pbs_pyr, x_anything_sharpa as xas  # noqa: E402
from scripts.g1d import scripted_demo as sd  # noqa: E402

TASK = "g1d_pick_pyramid_bottle"
ACCEPTANCE = "pick_pyramid_bottle_sharpa_v1"
STEP_LIM = 1400  # ~46.7 s at 30 Hz (+360 added automatically by collect.py -> 1760 on mobile_base_states env)
HOLD = 30  # frames (1.0 s at 30 Hz) final hold required for acceptance
TAIL = 15
RECORD_TO_END = True  # record full mobile approach -> cap extract -> chest handover -> body hold -> cap release

# Strict audit thresholds
MIN_LIFT_Z = 0.14  # m target bottle must remain lifted at episode end
MAX_TARGET_TILT_DEG = 18.0  # deg target bottle uprightness at episode end
MAX_OTHER_XY_DISTURB = 0.005  # m (5 mm!) max XY movement of ANY of the 5 non-target bottles across entire episode
MAX_OTHER_Z_DISTURB = 0.005  # m (5 mm!) max Z movement of ANY of the 5 non-target bottles
MAX_OTHER_TILT_DEG = 3.0  # deg max tilt of ANY of the 5 non-target bottles
MAX_POST_RELEASE_DROP = 0.025  # m max vertical sag after top hand releases cap (proves firm body grasp!)
MAX_LIVE_PEAK_DROP = MAX_POST_RELEASE_DROP  # m live frame-to-frame sag guard matching audit() strictly
MIN_ARM_HAND_TABLE_CLEARANCE_MM = 8.0  # mm strict tabletop clearance across all arm/hand links over tabletop

# ShenZhen Lab tabletop footprint in canonical room frame (scene_spec.json: length 1.20 m X, width 0.60 m y=[-0.60, 0])
ROOM_POS_CANONICAL = np.array([0.0, -0.30, 0.0], dtype=float)
TABLE_HEIGHT_DEFAULT = 0.75
TABLE_Y_MIN = -0.60
TABLE_X_ABS = 0.62  # 0.60 m half-length + 20 mm conservative pad

_STL_EXTREMA_CACHE: dict[Path, dict[str, np.ndarray]] = {}
_LINK_AABB_JSON = ROOT / "scripts/dexhands/g1d_sharpa_link_aabbs.json"
_SUPPORT_DIRS = np.asarray(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dy or dz],
    dtype=float,
)


def _load_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) >= 84:
        n_tri = struct.unpack("<I", data[80:84])[0]
        if 84 + n_tri * 50 == len(data):
            dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("a", "<u2")])
            arr = np.frombuffer(data[84:], dtype=dt)
            return np.vstack([arr["v0"], arr["v1"], arr["v2"]]).astype(np.float64)
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)


def load_arm_hand_stl_extrema(robot_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Load 26-direction convex support extrema (link-local m) for all left/right arm & hand URDF STL meshes."""
    rdir = (robot_dir or (ROOT / "real2sim/robot/g1d_sharpa_wave_w01_se")).resolve()
    cached = _STL_EXTREMA_CACHE.get(rdir)
    if cached is not None:
        return cached
    urdf_path = rdir / "robot.urdf"
    out: dict[str, np.ndarray] = {}
    if urdf_path.exists():
        root = ET.parse(urdf_path).getroot()
        for link in root.findall("link"):
            lname = link.attrib.get("name", "")
            if not (lname.startswith("left_") or lname.startswith("right_")):
                continue
            pts_all = []
            for tag in ("collision", "visual"):
                for elem in link.findall(tag):
                    geom = elem.find("geometry")
                    if geom is None:
                        continue
                    mesh = geom.find("mesh")
                    if mesh is None:
                        continue
                    fn = mesh.attrib.get("filename", "").replace("package://", "")
                    p = rdir / fn
                    if not p.exists():
                        parts = Path(fn).parts
                        for k in range(len(parts)):
                            cand = rdir / Path(*parts[k:])
                            if cand.exists():
                                p = cand
                                break
                    if not p.exists() or p.suffix.lower() != ".stl":
                        continue
                    verts = _load_stl_vertices(p)
                    if len(verts) == 0:
                        continue
                    scale = np.array([float(x) for x in mesh.attrib.get("scale", "1 1 1").split()], dtype=float)
                    ori = elem.find("origin")
                    xyz = (
                        np.array([float(x) for x in ori.attrib.get("xyz", "0 0 0").split()], dtype=float)
                        if ori is not None
                        else np.zeros(3, dtype=float)
                    )
                    rpy = (
                        np.array([float(x) for x in ori.attrib.get("rpy", "0 0 0").split()], dtype=float)
                        if ori is not None
                        else np.zeros(3, dtype=float)
                    )
                    r_mat = Rotation.from_euler("xyz", rpy).as_matrix()
                    pts_all.append((verts * scale) @ r_mat.T + xyz)
                if pts_all:
                    break
            if pts_all:
                v_cat = np.vstack(pts_all)
                idxs = sorted(set(np.argmax(v_cat @ _SUPPORT_DIRS.T, axis=0).tolist()))
                out[lname] = v_cat[idxs]
    if not out and _LINK_AABB_JSON.exists():
        raw_aabbs = json.loads(_LINK_AABB_JSON.read_text(encoding="utf-8"))
        for lname, (mn, mx) in raw_aabbs.items():
            out[lname] = np.asarray(
                [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])],
                dtype=float,
            )
    _STL_EXTREMA_CACHE[rdir] = out
    return out


def compute_table_clearance_mm(
    tracked_links: list[tuple[int, str, np.ndarray]],
    poses_wxyz: np.ndarray,
    env_origin: np.ndarray,
    *,
    table_z: float = TABLE_HEIGHT_DEFAULT,
    table_y_min: float = TABLE_Y_MIN,
    table_x_abs: float = TABLE_X_ABS,
    room_pos: np.ndarray | None = None,
    room_rot_inv: np.ndarray | None = None,
) -> tuple[float | None, str | None]:
    """Compute exact minimum vertical clearance (mm) above `table_z` for all arm/hand STL vertices over tabletop.

    When `room_pos` / `room_rot_inv` are provided (mobile-base transformed scene), vertices are mapped back into
    the canonical room/desk frame before testing the tabletop XY footprint (`y >= table_y_min, |x| <= table_x_abs`).
    """
    min_clr_m = float("inf")
    worst_link: str | None = None
    has_room_xform = room_pos is not None and room_rot_inv is not None
    for b_idx, lname, verts in tracked_links:
        pw = poses_wxyz[b_idx]
        pos = pw[:3] - env_origin
        r_mat = sd.from_wxyz(pw[3:7]).as_matrix()
        vw = verts @ r_mat.T + pos
        if has_room_xform:
            vd = (vw - room_pos) @ room_rot_inv.T + ROOM_POS_CANONICAL
        else:
            vd = vw
        over = (vd[:, 1] >= table_y_min) & (np.abs(vd[:, 0]) <= table_x_abs)
        if np.any(over):
            clr_m = float(vw[over, 2].min() - table_z)
            if clr_m < min_clr_m:
                min_clr_m = clr_m
                worst_link = lname
    if worst_link is None:
        return None, None
    return min_clr_m * 1000.0, worst_link


class Episode:
    """Episode wrapper for `g1d_pick_pyramid_bottle` with full 6-bottle disturbance, contact & mobile telemetry."""

    def __init__(self, env: Any, *, release_cap_after_body_grasp: bool | None = None) -> None:
        self.env = env
        self.lm = env.scene_manager.layout_manager
        self.expert_mode = dexhand_policy.resolve_expert_mode()
        if release_cap_after_body_grasp is None:
            env_val = os.environ.get("OFW_PYRAMID_RELEASE_CAP", "1").strip().lower()
            release_cap_after_body_grasp = env_val not in ("0", "false", "no")
        self.release_cap_after_body_grasp = bool(release_cap_after_body_grasp)
        self.reject: str | None = None
        self.state: dict[str, Any] = {}

        # Discover all 6 bottle labels, tabletop height, and room transform (for mobile-base desk footprint)
        env0_cfg = env.scene_manager.config["env0"]
        room_cfg = env0_cfg.get("Room") or {}
        rigid = env0_cfg["Rigid"]
        self.table_z = float(room_cfg.get("table_height", TABLE_HEIGHT_DEFAULT))
        r_pos = room_cfg.get("default_pos")
        r_ori = room_cfg.get("default_ori")
        if r_pos is not None and r_ori is not None:
            self._room_pos = np.asarray(r_pos, dtype=float).reshape(3)
            self._room_rot_inv = sd.from_wxyz(np.asarray(r_ori, dtype=float)).inv().as_matrix()
        else:
            self._room_pos = None
            self._room_rot_inv = None

        self.all_labels = sorted(e["label"] for es in rigid.values() for e in es)
        self.target_label = "target_bottle"
        self.other_labels = [lbl for lbl in self.all_labels if lbl != self.target_label]

        # Record exact initial poses after settle
        self.start_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for lbl in self.all_labels:
            p, q = self.lm.get_instance_pose(0, label=lbl)
            self.start_poses[lbl] = (sd.as_np(p).copy(), sd.as_np(q).copy())

        rm = env.robot_manager
        robots = [r for r in rm.robot_list if r.type == "target"]
        self.body_rb = next((r for r in robots if hasattr(r, "body_dims")), None)
        self.robots_by_arm = {}
        for r in robots:
            raw_arm = getattr(r, "arm_name", None)
            if raw_arm is not None and hasattr(rm, "process_name"):
                arm_label = str(rm.process_name(raw_arm))
            else:
                arm_label = str(getattr(r, "arm_key", getattr(r, "ee_link_name", getattr(r, "name", ""))))
            side = "left" if "left" in arm_label.lower() else "right"
            self.robots_by_arm[side] = r

        # Track ALL left/right arm & hand URDF STL link extrema against tabletop at every sim step
        self.art = None
        self._tracked_links: list[tuple[int, str, np.ndarray]] = []
        self._env_origin = np.zeros(3, dtype=float)
        robot_keys = getattr(rm, "robot_key", None)
        if robots and robot_keys is not None and len(robot_keys) > 0:
            try:
                self.art = robot_keys[rm.robot_list.index(robots[0])]
                if hasattr(env.scene_manager, "env_origins"):
                    self._env_origin = sd.as_np(env.scene_manager.env_origins[0])
                stl_ext = load_arm_hand_stl_extrema()
                for b_idx, lname in enumerate(list(getattr(self.art, "body_names", []) or [])):
                    if lname in stl_ext:
                        self._tracked_links.append((b_idx, lname, stl_ext[lname]))
            except Exception:
                self.art = None
                self._tracked_links = []

        self._cum_max_oxy = 0.0
        self._cum_max_oz = 0.0
        self._cum_max_otilt = 0.0
        self._cum_min_tbl_mm: float | None = None
        self._peak_target_dz = 0.0

        self.history: dict[str, list[Any]] = {
            "object_poses": [],
            "phase": [],
            "target_dz": [],
            "target_tilt": [],
            "max_other_xy": [],
            "max_other_z": [],
            "max_other_tilt": [],
            "body_contact_n": [],
            "cap_contact_n": [],
            "waist_yaw_deg": [],
            "waist_pitch_deg": [],
            "lift_m": [],
            "table_clearance_mm": [],
            "table_clearance_link": [],
        }

    def actions(self):
        return pbs_pyr.sharpa_pyramid_bottle_actions(
            self.env,
            target_label=self.target_label,
            release_cap_after_body_grasp=self.release_cap_after_body_grasp,
            state=self.state,
        )

    def _pose_tilt_deg(self, quat_wxyz: np.ndarray) -> float:
        rot = sd.from_wxyz(quat_wxyz)
        return float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2, 2], -1.0, 1.0))))

    def step(self) -> bool:
        """Record per-step telemetry and return True iff strict physical acceptance holds at this frame.

        Purely physics-based (no reliance on `self.state["phase"]`), so `collect.py` and open-loop
        `replay.py` evaluate identical acceptance semantics.
        """
        frame_poses = []
        tp = np.zeros(3, dtype=float)
        tq = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        max_oxy = 0.0
        max_oz = 0.0
        max_otilt = 0.0
        for lbl in self.all_labels:
            p, q = self.lm.get_instance_pose(0, label=lbl)
            p, q = sd.as_np(p), sd.as_np(q)
            frame_poses.append(np.concatenate([p, q]).astype(np.float32))
            if lbl == self.target_label:
                tp, tq = p, q
            else:
                p0 = self.start_poses[lbl][0]
                max_oxy = max(max_oxy, float(np.linalg.norm(p[:2] - p0[:2])))
                max_oz = max(max_oz, abs(float(p[2] - p0[2])))
                max_otilt = max(max_otilt, self._pose_tilt_deg(q))

        t_dz = float(tp[2] - self.start_poses[self.target_label][0][2])
        t_tilt = self._pose_tilt_deg(tq)
        self._peak_target_dz = max(self._peak_target_dz, t_dz)
        self._cum_max_oxy = max(self._cum_max_oxy, max_oxy)
        self._cum_max_oz = max(self._cum_max_oz, max_oz)
        self._cum_max_otilt = max(self._cum_max_otilt, max_otilt)

        body_f = 0.0
        cap_f = 0.0
        body_key = str(self.state.get("body_arm_key", ""))
        pick_key = str(self.state.get("pick_arm_key", ""))
        for side_tag, rb in self.robots_by_arm.items():
            f5 = xas.read_fingertip_forces(self.env, rb)
            if f5 is not None:
                val = float(np.max(f5))
                if body_key.startswith(side_tag):
                    body_f = val
                elif pick_key.startswith(side_tag):
                    cap_f = val

        wy = 0.0
        wp = 0.0
        lf = 0.0
        if self.body_rb is not None:
            bst = self.env.robot_manager.get_body_state(self.body_rb, env_idx_list=[0])[0]
            ws = bst.get("waist_joint_state")
            if ws is not None and len(ws) > 0:
                wy = float(np.degrees(ws[0]))
                wp = float(np.degrees(ws[1])) if len(ws) > 1 else 0.0
            ls = bst.get("lift_joint_state")
            if ls is not None and len(ls) > 0:
                lf = float(ls[0])

        tbl_clr_mm: float | None = None
        tbl_clr_link: str | None = None
        if self.art is not None and self._tracked_links:
            poses_wxyz = sd.as_np(pose_wxyz(self.art.data.body_link_pose_w[0])).reshape(-1, 7)
            tbl_clr_mm, tbl_clr_link = compute_table_clearance_mm(
                self._tracked_links,
                poses_wxyz,
                self._env_origin,
                table_z=self.table_z,
                room_pos=self._room_pos,
                room_rot_inv=self._room_rot_inv,
            )
            if tbl_clr_mm is not None:
                self._cum_min_tbl_mm = (
                    tbl_clr_mm if self._cum_min_tbl_mm is None else min(self._cum_min_tbl_mm, tbl_clr_mm)
                )

        self.history["object_poses"].append(np.asarray(frame_poses, dtype=np.float32))
        self.history["phase"].append(str(self.state.get("phase", "init")))
        self.history["target_dz"].append(t_dz)
        self.history["target_tilt"].append(t_tilt)
        self.history["max_other_xy"].append(max_oxy)
        self.history["max_other_z"].append(max_oz)
        self.history["max_other_tilt"].append(max_otilt)
        self.history["body_contact_n"].append(body_f)
        self.history["cap_contact_n"].append(cap_f)
        self.history["waist_yaw_deg"].append(wy)
        self.history["waist_pitch_deg"].append(wp)
        self.history["lift_m"].append(lf)
        self.history["table_clearance_mm"].append(tbl_clr_mm)
        self.history["table_clearance_link"].append(tbl_clr_link)

        ok_target = t_dz >= MIN_LIFT_Z and t_tilt <= MAX_TARGET_TILT_DEG
        ok_sag = (self._peak_target_dz - t_dz) <= MAX_LIVE_PEAK_DROP
        ok_others = (
            self._cum_max_oxy <= MAX_OTHER_XY_DISTURB
            and self._cum_max_oz <= MAX_OTHER_Z_DISTURB
            and self._cum_max_otilt <= MAX_OTHER_TILT_DEG
        )
        ok_table = self._cum_min_tbl_mm is None or self._cum_min_tbl_mm >= MIN_ARM_HAND_TABLE_CLEARANCE_MM
        return bool(ok_target and ok_sag and ok_others and ok_table)

    def privileged(self) -> dict[str, np.ndarray]:
        """HDF5-safe per-frame numeric arrays written under `privileged/` for independent `audit.py` verification."""
        h = self.history
        n = len(h["target_dz"])
        obj_poses = (
            np.stack(h["object_poses"], axis=0).astype(np.float32)
            if n
            else np.zeros((0, len(self.all_labels), 7), dtype=np.float32)
        )
        tbl_arr = np.asarray(
            [np.nan if v is None else float(v) for v in h["table_clearance_mm"]],
            dtype=np.float32,
        )
        return {
            "object_poses": obj_poses,
            "target_dz": np.asarray(h["target_dz"], dtype=np.float32),
            "target_tilt": np.asarray(h["target_tilt"], dtype=np.float32),
            "max_other_xy": np.asarray(h["max_other_xy"], dtype=np.float32),
            "max_other_z": np.asarray(h["max_other_z"], dtype=np.float32),
            "max_other_tilt": np.asarray(h["max_other_tilt"], dtype=np.float32),
            "body_contact_n": np.asarray(h["body_contact_n"], dtype=np.float32),
            "cap_contact_n": np.asarray(h["cap_contact_n"], dtype=np.float32),
            "waist_yaw_deg": np.asarray(h["waist_yaw_deg"], dtype=np.float32),
            "waist_pitch_deg": np.asarray(h["waist_pitch_deg"], dtype=np.float32),
            "lift_m": np.asarray(h["lift_m"], dtype=np.float32),
            "table_clearance_mm": tbl_arr,
        }

    def summary(self) -> dict[str, Any]:
        """JSON-serializable summary metrics written to `episode_XXXXXX.json` sidecar."""
        h = self.history
        n = len(h["target_dz"])
        dz_at_release = None
        min_dz_after_release = None
        for ph, dz in zip(h["phase"], h["target_dz"]):
            if ph in ("cap_release", "body_hold_verify", "done"):
                if dz_at_release is None:
                    dz_at_release = dz
                min_dz_after_release = dz if min_dz_after_release is None else min(min_dz_after_release, dz)
        post_release_drop = (
            max(0.0, float(dz_at_release - min_dz_after_release))
            if (dz_at_release is not None and min_dz_after_release is not None)
            else 0.0
        )

        body_forces_active = [
            f
            for ph, f in zip(h["phase"], h["body_contact_n"])
            if ph in ("body_grasp", "bimanual_hold", "cap_release", "body_hold_verify", "done")
        ]
        lift_tilts = [
            t for ph, t in zip(h["phase"], h["target_tilt"]) if ph in ("cap_grasp", "vertical_lift", "carry_transfer")
        ]
        handoff_tilts = [
            t
            for ph, t in zip(h["phase"], h["target_tilt"])
            if ph in ("body_grasp", "bimanual_hold", "cap_release", "body_hold_verify", "done")
        ]

        wy_arr = np.asarray(h["waist_yaw_deg"], dtype=float) if n else np.zeros(1)
        wp_arr = np.asarray(h["waist_pitch_deg"], dtype=float) if n else np.zeros(1)
        lf_arr = np.asarray(h["lift_m"], dtype=float) if n else np.zeros(1)
        dt = 1.0 / 30.0
        wy_vel = np.diff(wy_arr) / dt if len(wy_arr) > 1 else np.zeros(1)
        wp_vel = np.diff(wp_arr) / dt if len(wp_arr) > 1 else np.zeros(1)
        wy_acc = np.diff(wy_vel) / dt if len(wy_vel) > 1 else np.zeros(1)
        wp_acc = np.diff(wp_vel) / dt if len(wp_vel) > 1 else np.zeros(1)
        post_preshape_wp = [
            p for ph, p in zip(h["phase"], h["waist_pitch_deg"]) if ph not in ("init", "mobile_approach", "pre_shape")
        ]
        wp_osc_deg = float(max(post_preshape_wp) - min(post_preshape_wp)) if post_preshape_wp else 0.0
        phase_wy_p2p: dict[str, float] = {}
        phase_wy_max: dict[str, float] = {}
        for ph, yv in zip(h["phase"], h["waist_yaw_deg"]):
            phase_wy_max[ph] = max(phase_wy_max.get(ph, 0.0), abs(float(yv)))
        for ph in dict.fromkeys(h["phase"]):
            vals = [float(yv) for p, yv in zip(h["phase"], h["waist_yaw_deg"]) if p == ph]
            phase_wy_p2p[ph] = round(max(vals) - min(vals), 3) if vals else 0.0
            phase_wy_max[ph] = round(phase_wy_max[ph], 3)

        min_tbl_mm: float | None = None
        min_tbl_link: str | None = None
        min_tbl_phase: str | None = None
        phase_tbl_min: dict[str, float] = {}
        for ph, clr_mm, lname in zip(h["phase"], h["table_clearance_mm"], h["table_clearance_link"]):
            if clr_mm is None:
                continue
            val = float(clr_mm)
            if min_tbl_mm is None or val < min_tbl_mm:
                min_tbl_mm = val
                min_tbl_link = lname
                min_tbl_phase = ph
            if ph not in phase_tbl_min or val < phase_tbl_min[ph]:
                phase_tbl_min[ph] = val
        phase_tbl_min = {k: round(v, 2) for k, v in phase_tbl_min.items()}

        out: dict[str, Any] = {
            "labels": list(self.all_labels),
            "start": [self.start_poses[lbl][0].round(5).tolist() for lbl in self.all_labels],
            "expert_mode": self.expert_mode,
            "grasp_type": "top_cap_tripod_to_body_power_wrap",
            "release_cap_after_body_grasp": self.release_cap_after_body_grasp,
            "pick_arm": self.state.get("pick_arm_key", ""),
            "body_arm": self.state.get("body_arm_key", ""),
            "final_phase": h["phase"][-1] if n else "init",
            "stages": dict(self.state.get("stages", {})),
            "target_dz_end": float(h["target_dz"][-1]) if n else 0.0,
            "target_dz_max": float(max(h["target_dz"])) if n else 0.0,
            "target_tilt_end_deg": float(h["target_tilt"][-1]) if n else 90.0,
            "target_tilt_max_lift_deg": round(float(max(lift_tilts)), 2) if lift_tilts else 0.0,
            "target_tilt_max_handoff_deg": round(float(max(handoff_tilts)), 2) if handoff_tilts else 0.0,
            "max_other_xy_m": float(max(h["max_other_xy"])) if n else 0.0,
            "max_other_z_m": float(max(h["max_other_z"])) if n else 0.0,
            "max_other_tilt_deg": float(max(h["max_other_tilt"])) if n else 0.0,
            "post_release_drop_m": round(post_release_drop, 5),
            "body_hand_peak_force_n": float(max(body_forces_active)) if body_forces_active else 0.0,
            "waist_yaw_max_abs_deg": float(np.max(np.abs(wy_arr))) if n else 0.0,
            "waist_yaw_p2p_deg": round(float(np.max(wy_arr) - np.min(wy_arr)), 3) if n else 0.0,
            "waist_pitch_p2p_deg": round(float(np.max(wp_arr) - np.min(wp_arr)), 3) if n else 0.0,
            "waist_pitch_osc_deg": round(wp_osc_deg, 3),
            "waist_yaw_vel_max_dps": round(float(np.max(np.abs(wy_vel))), 2),
            "waist_pitch_vel_max_dps": round(float(np.max(np.abs(wp_vel))), 2),
            "waist_yaw_acc_rms_dps2": round(float(np.sqrt(np.mean(wy_acc**2))), 2),
            "waist_pitch_acc_rms_dps2": round(float(np.sqrt(np.mean(wp_acc**2))), 2),
            "lift_min_m": round(float(np.min(lf_arr)), 4) if n else 0.0,
            "lift_max_m": round(float(np.max(lf_arr)), 4) if n else 0.0,
            "lift_total_travel_m": round(float(np.sum(np.abs(np.diff(lf_arr)))), 4) if len(lf_arr) > 1 else 0.0,
            "min_arm_hand_table_clearance_mm": round(min_tbl_mm, 2) if min_tbl_mm is not None else None,
            "min_arm_hand_table_clearance_link": min_tbl_link,
            "min_arm_hand_table_clearance_phase": min_tbl_phase,
            "phase_min_table_clearance_mm": phase_tbl_min,
            "phase_waist_yaw_p2p_deg": phase_wy_p2p,
            "phase_waist_yaw_max_abs_deg": phase_wy_max,
            "stage_attribution": {
                "stages": dict(self.state.get("stages", {})),
                "final_phase": h["phase"][-1] if n else "init",
            },
        }
        for k in ("mobile_approach", "base_world_xy", "base_yaw_deg", "target_local_xy"):
            if k in self.state:
                out[k] = self.state[k]
        return out


def audit(privileged: dict[str, Any], quality: dict[str, Any] | None = None) -> dict[str, Any]:
    """Strict episode acceptance criteria (supports both HDF5 array `privileged` + `quality` and summary-dict calls):
    1. Target bottle lifted >= 0.14 m and held upright (<= 18 deg) across the final HOLD frames.
    2. ALL 5 non-target bottles strictly undisturbed (XY <= 5 mm, Z <= 5 mm, tilt <= 3 deg across entire episode).
    3. Reached final hold phase cleanly with <= 25 mm sag after top cap release & >= 8 mm tabletop clearance.
    """
    q = quality or {}
    # Mode A: per-frame HDF5 NumPy arrays (independent `audit.py` verification)
    if "target_dz" in privileged and np.ndim(privileged["target_dz"]) == 1:
        tdz = np.asarray(privileged["target_dz"], dtype=float)
        ttilt = np.asarray(privileged["target_tilt"], dtype=float)
        oxy_arr = np.asarray(privileged["max_other_xy"], dtype=float)
        oz_arr = np.asarray(privileged["max_other_z"], dtype=float)
        otilt_arr = np.asarray(privileged["max_other_tilt"], dtype=float)
        n = int(len(tdz))
        expected_n = int(q.get("frames", n))
        assert n == expected_n and n > 60, f"episode frame mismatch/short ({n} vs {expected_n})"
        if "object_poses" in privileged:
            poses = np.asarray(privileged["object_poses"])
            assert poses.shape[0] == n and poses.shape[2] == 7, poses.shape

        # Recompute strict end-of-episode HOLD window from raw HDF5 arrays
        dz_hold_min = float(np.min(tdz[-HOLD:]))
        tilt_hold_max = float(np.max(ttilt[-HOLD:]))
        dz_end = float(tdz[-1])
        tilt_end = float(ttilt[-1])
        oxy = float(np.max(oxy_arr))
        oz = float(np.max(oz_arr))
        otilt = float(np.max(otilt_arr))

        assert dz_hold_min >= MIN_LIFT_Z, f"target_dz_hold_min={dz_hold_min:.3f}m < {MIN_LIFT_Z}m"
        assert tilt_hold_max <= MAX_TARGET_TILT_DEG, (
            f"target_tilt_hold_max={tilt_hold_max:.1f}deg > {MAX_TARGET_TILT_DEG}deg"
        )
        assert oxy <= MAX_OTHER_XY_DISTURB, (
            f"neighbor bottle moved horizontally: max_other_xy={oxy * 1000:.2f}mm > {MAX_OTHER_XY_DISTURB * 1000:.1f}mm"
        )
        assert oz <= MAX_OTHER_Z_DISTURB, (
            f"neighbor bottle moved vertically: max_other_z={oz * 1000:.2f}mm > {MAX_OTHER_Z_DISTURB * 1000:.1f}mm"
        )
        assert otilt <= MAX_OTHER_TILT_DEG, (
            f"neighbor bottle tilted: max_other_tilt={otilt:.2f}deg > {MAX_OTHER_TILT_DEG}deg"
        )

        final_phase = str(q.get("final_phase", "done"))
        assert final_phase in ("done", "body_hold_verify", "bimanual_hold"), f"incomplete final_phase={final_phase!r}"
        drop = float(q.get("post_release_drop_m", 0.0))
        if q.get("release_cap_after_body_grasp", True):
            assert drop <= MAX_POST_RELEASE_DROP, (
                f"bottle sagged after cap release: post_release_drop={drop * 1000:.1f}mm "
                f"> {MAX_POST_RELEASE_DROP * 1000:.1f}mm"
            )

        min_tbl_clr_mm: float | None = None
        if "table_clearance_mm" in privileged:
            tbl = np.asarray(privileged["table_clearance_mm"], dtype=float)
            finite = tbl[np.isfinite(tbl)]
            if finite.size > 0:
                min_tbl_clr_mm = float(np.min(finite))
        elif q.get("min_arm_hand_table_clearance_mm") is not None:
            min_tbl_clr_mm = float(q["min_arm_hand_table_clearance_mm"])
        if min_tbl_clr_mm is not None:
            assert min_tbl_clr_mm >= MIN_ARM_HAND_TABLE_CLEARANCE_MM, (
                f"arm/hand too close to tabletop: min_arm_hand_table_clearance_mm={min_tbl_clr_mm:.2f}mm "
                f"< {MIN_ARM_HAND_TABLE_CLEARANCE_MM:.1f}mm"
            )

        return {
            "task": q.get("task", TASK),
            "frames_checked": HOLD,
            "target_dz_end_m": round(dz_end, 4),
            "target_dz_hold_min_m": round(dz_hold_min, 4),
            "target_tilt_end_deg": round(tilt_end, 2),
            "max_other_xy_mm": round(oxy * 1000.0, 2),
            "max_other_z_mm": round(oz * 1000.0, 2),
            "max_other_tilt_deg": round(otilt, 2),
            "post_release_drop_mm": round(drop * 1000.0, 2),
            "min_arm_hand_table_clearance_mm": (
                round(float(min_tbl_clr_mm), 2) if min_tbl_clr_mm is not None else None
            ),
            "accepted": True,
        }

    # Mode B: direct scalar summary dict
    assert privileged.get("frames", 0) > 60, f"episode too short ({privileged.get('frames')})"
    dz_end = float(privileged.get("target_dz_end", 0.0))
    tilt_end = float(privileged.get("target_tilt_end_deg", 90.0))
    oxy = float(privileged.get("max_other_xy_m", 1.0))
    oz = float(privileged.get("max_other_z_m", 1.0))
    otilt = float(privileged.get("max_other_tilt_deg", 90.0))
    drop = float(privileged.get("post_release_drop_m", 1.0))
    final_phase = str(privileged.get("final_phase", ""))

    assert dz_end >= MIN_LIFT_Z, f"target_dz_end={dz_end:.3f}m < {MIN_LIFT_Z}m"
    assert tilt_end <= MAX_TARGET_TILT_DEG, f"target_tilt_end={tilt_end:.1f}deg > {MAX_TARGET_TILT_DEG}deg"
    assert oxy <= MAX_OTHER_XY_DISTURB, (
        f"neighbor bottle moved horizontally: max_other_xy={oxy * 1000:.2f}mm > {MAX_OTHER_XY_DISTURB * 1000:.1f}mm"
    )
    assert oz <= MAX_OTHER_Z_DISTURB, (
        f"neighbor bottle moved vertically: max_other_z={oz * 1000:.2f}mm > {MAX_OTHER_Z_DISTURB * 1000:.1f}mm"
    )
    assert otilt <= MAX_OTHER_TILT_DEG, (
        f"neighbor bottle tilted: max_other_tilt={otilt:.2f}deg > {MAX_OTHER_TILT_DEG}deg"
    )
    assert final_phase in ("done", "body_hold_verify", "bimanual_hold"), f"incomplete final_phase={final_phase!r}"
    if privileged.get("release_cap_after_body_grasp", True):
        assert drop <= MAX_POST_RELEASE_DROP, (
            f"bottle sagged after cap release: post_release_drop={drop * 1000:.1f}mm "
            f"> {MAX_POST_RELEASE_DROP * 1000:.1f}mm"
        )
    min_tbl_clr_mm = privileged.get("min_arm_hand_table_clearance_mm")
    if min_tbl_clr_mm is not None:
        assert float(min_tbl_clr_mm) >= MIN_ARM_HAND_TABLE_CLEARANCE_MM, (
            f"arm/hand too close to tabletop: min_arm_hand_table_clearance_mm={float(min_tbl_clr_mm):.2f}mm "
            f"< {MIN_ARM_HAND_TABLE_CLEARANCE_MM:.1f}mm"
        )

    return {
        "target_dz_end_m": round(dz_end, 4),
        "target_tilt_end_deg": round(tilt_end, 2),
        "target_tilt_max_lift_deg": round(float(privileged.get("target_tilt_max_lift_deg", 0.0)), 2),
        "target_tilt_max_handoff_deg": round(float(privileged.get("target_tilt_max_handoff_deg", 0.0)), 2),
        "max_other_xy_mm": round(oxy * 1000.0, 2),
        "max_other_z_mm": round(oz * 1000.0, 2),
        "max_other_tilt_deg": round(otilt, 2),
        "post_release_drop_mm": round(drop * 1000.0, 2),
        "body_hand_peak_force_n": round(float(privileged.get("body_hand_peak_force_n", 0.0)), 2),
        "waist_yaw_max_abs_deg": round(float(privileged.get("waist_yaw_max_abs_deg", 0.0)), 2),
        "waist_yaw_p2p_deg": round(float(privileged.get("waist_yaw_p2p_deg", 0.0)), 2),
        "waist_pitch_osc_deg": round(float(privileged.get("waist_pitch_osc_deg", 0.0)), 2),
        "lift_total_travel_m": round(float(privileged.get("lift_total_travel_m", 0.0)), 4),
        "min_arm_hand_table_clearance_mm": (round(float(min_tbl_clr_mm), 2) if min_tbl_clr_mm is not None else None),
        "accepted": True,
    }


__all__ = ["ACCEPTANCE", "HOLD", "RECORD_TO_END", "STEP_LIM", "TAIL", "TASK", "Episode", "audit"]
