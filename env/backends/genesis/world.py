"""Genesis multi-env world wrapper with static-topology soft-reuse and velocity-ramped PD drives.

Lazy-imports ``genesis`` only inside ``compile()`` / initialization so CPU hosts without
``genesis-world`` installed can import and test this module via ``gs_module`` injection.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from env.backends._common import JointSpeedLimiter, per_joint_drives


def _pose_to_mat(pos, quat) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-9:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        q = q / norm
    w, x, y, z = q
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
    T[:3, 3] = p
    return T


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _load_genesis(gs_module: Any = None) -> Any:
    if gs_module is not None:
        return gs_module
    try:
        import genesis as gs
    except ImportError as exc:
        raise RuntimeError(
            "Genesis backend requires `genesis-world` (run inside ofw-genesis-v1.sif or install genesis-world)."
        ) from exc
    return gs


def _to_numpy(x: Any, dtype=np.float64) -> np.ndarray:
    if x is None:
        return np.array([], dtype=dtype)
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(dtype)
    return np.asarray(x, dtype=dtype)


@dataclass
class _ItemSpec:
    name: str
    kind: str  # "box" | "urdf" | "mesh"
    asset_path: str | None
    size: tuple[float, float, float] | None
    scale: tuple[float, float, float]
    fixed: bool
    pos: list[float]
    quat: list[float]
    color: tuple[float, float, float] | None = None
    friction: float | None = None
    mass: float | None = None
    convexify: bool = True


class GenesisWorld:
    """One batched Genesis ``gs.Scene`` managing ``num_envs`` parallel environments.

    Tracks a deterministic ``topology_signature()`` over robots, item asset paths/types/scales,
    and cameras. When ``compile()`` is called after a pose-only reset (same topology), it
    skips ``scene.build()`` and soft-resets entity poses and joint drives in place.
    """

    def __init__(
        self,
        num_envs: int,
        timestep: float,
        *,
        env_spacing: float = 2.5,
        substeps: int = 2,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        device: str = "cuda",
        gs_module: Any = None,
    ):
        self.num_envs = int(num_envs)
        self.timestep = float(timestep)
        self.env_spacing = float(env_spacing)
        self.substeps = max(1, int(substeps))
        self.gravity = tuple(float(v) for v in gravity)
        self.device = str(device)
        self._gs = gs_module
        self._gs_initialized = gs_module is not None

        self.robots: dict[str, tuple[Any, list[float], list[float]]] = {}
        self.robot_entities: dict[str, Any] = {}
        self.drives: dict[str, JointSpeedLimiter] = {}
        self.robot_joint_names: dict[str, list[str]] = {}
        self.robot_body_names: dict[str, list[str]] = {}
        self.robot_joint_limits: dict[str, np.ndarray] = {}
        self.robot_kp: dict[str, np.ndarray] = {}
        self.robot_kd: dict[str, np.ndarray] = {}

        self.items: dict[str, _ItemSpec] = {}
        self.item_entities: dict[str, Any] = {}
        self.continuum_items: dict[str, dict[str, Any]] = {}
        self.continuum_entities: dict[str, Any] = {}
        self.lights: list[dict[str, Any]] = []
        self.cameras: dict[str, dict[str, Any]] = {}
        self.camera_entities: dict[str, Any] = {}

        self.scene: Any = None
        self.current_time: float = 0.0
        self.version: int = 0
        self.compile_count: int = 0
        self.soft_reuse_count: int = 0
        self._built_signature: str | None = None

    def _ensure_gs(self) -> Any:
        gs = _load_genesis(self._gs)
        if not self._gs_initialized:
            backend_pref = getattr(gs, "gpu", None) if "cuda" in self.device else getattr(gs, "cpu", None)
            if hasattr(gs, "init"):
                try:
                    gs.init(backend=backend_pref)
                except Exception:  # noqa: BLE001
                    pass  # already initialized in this process
            self._gs_initialized = True
        self._gs = gs
        return gs

    def add_robot(self, prefix: str, robot_spec: Any, pos, quat) -> None:
        self.robots[prefix] = (robot_spec, [float(v) for v in pos], [float(v) for v in quat])

    def add_item(
        self,
        name: str,
        *,
        kind: str,
        pos=(0.0, 0.0, 0.0),
        quat=(1.0, 0.0, 0.0, 0.0),
        asset_path: str | None = None,
        size: tuple[float, float, float] | None = None,
        scale=(1.0, 1.0, 1.0),
        fixed: bool = False,
        color=None,
        friction: float | None = None,
        mass: float | None = None,
        convexify: bool = True,
    ) -> None:
        self.items[name] = _ItemSpec(
            name=name,
            kind=kind,
            asset_path=str(asset_path) if asset_path else None,
            size=tuple(float(v) for v in size) if size is not None else None,
            scale=tuple(float(v) for v in scale),
            fixed=bool(fixed),
            pos=[float(v) for v in pos],
            quat=[float(v) for v in quat],
            color=tuple(float(v) for v in color[:3]) if color is not None and len(color) >= 3 else None,
            friction=float(friction) if friction is not None else None,
            mass=float(mass) if mass is not None else None,
            convexify=bool(convexify),
        )

    def remove_item(self, name: str) -> None:
        self.items.pop(name, None)

    def add_continuum_item(self, name: str, spec: dict[str, Any]) -> None:
        self.continuum_items[name] = dict(spec)

    def remove_continuum_item(self, name: str) -> None:
        self.continuum_items.pop(name, None)
        self.continuum_entities.pop(name, None)

    def camera_world_pose(self, name: str, env_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Compose live mount-link world pose with local camera pose (OpenGL ``wxyz`` frame)."""
        cam = self.cameras[name]
        T_local = _pose_to_mat(cam["pos"], cam["quat"])
        mount = cam.get("body")
        if mount:
            for prefix, ent in self.robot_entities.items():
                bodies = self.robot_body_names.get(prefix, ())
                if mount not in bodies or not hasattr(ent, "get_links_pos"):
                    continue
                idx = bodies.index(mount)
                lpos = _to_numpy(ent.get_links_pos(), dtype=np.float64).reshape(self.num_envs, len(bodies), 3)
                lquat = _to_numpy(ent.get_links_quat(), dtype=np.float64).reshape(self.num_envs, len(bodies), 4)
                e = min(int(env_id), self.num_envs - 1)
                T_link = _pose_to_mat(lpos[e, idx], lquat[e, idx])
                T_world = T_link @ T_local
                q = _mat_to_quat_wxyz(T_world[:3, :3])
                return T_world[:3, 3].copy(), q / max(float(np.linalg.norm(q)), 1e-9)
        return np.asarray(cam["pos"], dtype=np.float64), np.asarray(cam["quat"], dtype=np.float64)

    def _apply_camera_transform(self, name: str, env_id: int = 0) -> None:
        cam = self.camera_entities.get(name)
        if cam is None or not hasattr(cam, "set_pose"):
            return
        pos, quat = self.camera_world_pose(name, env_id=env_id)
        T = _pose_to_mat(pos, quat).astype(np.float32)
        try:
            cam.set_pose(transform=T)
        except TypeError:
            cam.set_pose(pos=pos.astype(np.float32))

    def set_camera_pose(self, name: str, pos, quat) -> None:
        if name not in self.cameras:
            raise KeyError(f"Unknown camera {name!r}")
        self.cameras[name]["pos"] = [float(v) for v in pos]
        self.cameras[name]["quat"] = [float(v) for v in quat]
        self._apply_camera_transform(name)

    def topology_signature(self) -> str:
        """Deterministic hash of static scene structure (robots, item asset paths/types/scales, cameras)."""
        payload = {
            "num_envs": self.num_envs,
            "robots": sorted(
                (p, str(spec.urdf_path), bool(spec.fix_base), bool(spec.self_collisions))
                for p, (spec, _, _) in self.robots.items()
            ),
            "items": sorted(
                (it.name, it.kind, it.asset_path, it.size, it.scale, it.fixed) for it in self.items.values()
            ),
            "continuum_items": sorted(
                (
                    cname,
                    spec.get("domain"),
                    spec.get("solver"),
                    spec.get("asset_path"),
                    spec.get("bounds"),
                    spec.get("size"),
                    spec.get("scale"),
                    spec.get("density"),
                )
                for cname, spec in self.continuum_items.items()
            ),
            "cameras": sorted(
                (cname, cfg.get("res"), float(cfg.get("fov", 60.0)), cfg.get("body"))
                for cname, cfg in self.cameras.items()
            ),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def _add_entity_for_item(self, gs: Any, scene: Any, item: _ItemSpec) -> Any:
        surface = gs.surfaces.Default(color=item.color) if item.color is not None else None
        material = gs.materials.Rigid(friction=item.friction) if item.friction is not None else None
        kwargs = {k: v for k, v in (("surface", surface), ("material", material)) if v is not None}
        if item.kind == "box":
            size = item.size or item.scale
            morph = gs.morphs.Box(size=size, pos=item.pos, quat=item.quat, fixed=item.fixed)
        elif item.kind == "urdf" or (item.asset_path and Path(item.asset_path).suffix.lower() == ".urdf"):
            urdf_kwargs: dict[str, Any] = dict(
                file=item.asset_path,
                pos=item.pos,
                quat=item.quat,
                scale=item.scale[0] if len(set(item.scale)) == 1 else item.scale,
                fixed=item.fixed,
                convexify=item.convexify,
            )
            # Multi-part CoACD URDFs already carry convex pieces; avoid Genesis collapsing concave cavities.
            if (
                item.asset_path
                and Path(item.asset_path).is_file()
                and "collision_part_" in Path(item.asset_path).read_text(encoding="utf-8", errors="ignore")
            ):
                urdf_kwargs["convexify"] = False
            morph = gs.morphs.URDF(**urdf_kwargs)
        else:
            morph = gs.morphs.Mesh(
                file=item.asset_path,
                pos=item.pos,
                quat=item.quat,
                scale=item.scale,
                fixed=item.fixed,
                convexify=item.convexify,
            )
        return scene.add_entity(morph, **kwargs)

    def _bind_robot_drives(self, prefix: str, spec: Any, entity: Any) -> None:
        joints = list(getattr(entity, "joint_names", None) or [j.name for j in getattr(entity, "joints", [])])
        bodies = list(getattr(entity, "link_names", None) or [ln.name for ln in getattr(entity, "links", [])])
        self.robot_joint_names[prefix] = joints
        self.robot_body_names[prefix] = bodies
        drive_map = per_joint_drives(spec, joints)
        kps = [drive_map[j][0] if j in drive_map else 0.0 for j in joints]
        kds = [drive_map[j][1] if j in drive_map else 0.0 for j in joints]
        efforts = [drive_map[j][2] if j in drive_map else None for j in joints]
        vels = [drive_map[j][3] if j in drive_map else None for j in joints]
        self.robot_kp[prefix] = np.asarray(kps, dtype=np.float32)
        self.robot_kd[prefix] = np.asarray(kds, dtype=np.float32)
        self.drives[prefix] = JointSpeedLimiter(self.num_envs, joints, vels, efforts)
        limits = getattr(entity, "dof_limits", None)
        if limits is not None:
            lim_arr = _to_numpy(limits, dtype=np.float64)
            if lim_arr.ndim == 2 and lim_arr.shape == (len(joints), 2):
                self.robot_joint_limits[prefix] = lim_arr
            else:
                self.robot_joint_limits[prefix] = np.tile(np.array([-np.pi, np.pi]), (len(joints), 1))
        else:
            self.robot_joint_limits[prefix] = np.tile(np.array([-np.pi, np.pi]), (len(joints), 1))
        if hasattr(entity, "set_dofs_kp") and len(kps):
            entity.set_dofs_kp(self.robot_kp[prefix])
        if hasattr(entity, "set_dofs_kv") and len(kds):
            entity.set_dofs_kv(self.robot_kd[prefix])
        if hasattr(entity, "set_dofs_force_range") and len(efforts):
            lo = np.array([-np.inf if e is None else -float(e) for e in efforts], dtype=np.float32)
            hi = np.array([np.inf if e is None else float(e) for e in efforts], dtype=np.float32)
            entity.set_dofs_force_range(lo, hi)

    def _soft_reset_poses(self) -> None:
        for name, item in self.items.items():
            if name in self.item_entities:
                self.set_item_pose(name, item.pos, item.quat)
        for prefix, (spec, _, _) in self.robots.items():
            ent = self.robot_entities.get(prefix)
            drive = self.drives.get(prefix)
            if ent is not None and drive is not None:
                q_now = _to_numpy(ent.get_dofs_position(), dtype=np.float64)
                if q_now.size:
                    q_now = q_now.reshape(self.num_envs, -1)[:, : drive.n_joints]
                    drive.teleport(q_now)

    def compile(self, *, force: bool = False) -> bool:
        """Build the Genesis scene, or soft-reset poses if topology signature matches.

        Returns ``True`` if a full ``scene.build()`` ran, ``False`` if the existing static scene was reused.
        """
        sig = self.topology_signature()
        if self.scene is not None and not force and sig == self._built_signature:
            self.soft_reuse_count += 1
            self._soft_reset_poses()
            return False

        gs = self._ensure_gs()
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.timestep, substeps=self.substeps, gravity=self.gravity),
            rigid_options=gs.options.RigidOptions(enable_collision=True, enable_joint_limit=True),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        self.robot_entities.clear()
        self.item_entities.clear()
        self.continuum_entities.clear()
        self.camera_entities.clear()

        for prefix, (spec, pos, quat) in self.robots.items():
            morph = gs.morphs.URDF(
                file=spec.urdf_path,
                pos=pos,
                quat=quat,
                fixed=bool(spec.fix_base),
                merge_fixed_links=False,
                convexify=True,
            )
            self.robot_entities[prefix] = scene.add_entity(morph)

        for name, item in self.items.items():
            self.item_entities[name] = self._add_entity_for_item(gs, scene, item)

        if self.continuum_items:
            from env.backends.genesis.continuum import build_genesis_continuum_entity

            for cname, cspec in self.continuum_items.items():
                self.continuum_entities[cname] = build_genesis_continuum_entity(gs, scene, cspec)

        for cname, ccfg in self.cameras.items():
            res = tuple(ccfg.get("res") or (640, 480))
            clipping = tuple(ccfg.get("clipping") or (0.01, 20.0))
            self.camera_entities[cname] = scene.add_camera(
                res=res,
                pos=tuple(ccfg.get("pos") or (0.0, 0.0, 1.0)),
                lookat=tuple(ccfg.get("lookat") or (0.5, 0.0, 0.75)),
                fov=float(ccfg.get("fov") or 58.0),
                near=float(clipping[0]),
                far=float(clipping[1]),
                GUI=False,
            )

        scene.build(n_envs=self.num_envs, env_spacing=(self.env_spacing, self.env_spacing))
        self.scene = scene
        for prefix, (spec, _, _) in self.robots.items():
            self._bind_robot_drives(prefix, spec, self.robot_entities[prefix])
        for cname in self.cameras:
            self._apply_camera_transform(cname)
        self._built_signature = sig
        self.version += 1
        self.compile_count += 1
        return True

    def step(self) -> None:
        if self.scene is None:
            raise RuntimeError("GenesisWorld.step() called before compile()")
        for prefix, drive in self.drives.items():
            ent = self.robot_entities[prefix]
            q_ref = drive.step(self.timestep)
            if hasattr(ent, "control_dofs_position") and drive.n_joints > 0:
                target = q_ref[0] if self.num_envs == 1 else q_ref
                ent.control_dofs_position(target.astype(np.float32))
        self.scene.step()
        self.current_time += self.timestep

    def item_pose(self, name: str, env_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
        ent = self.item_entities.get(name)
        if ent is None:
            item = self.items[name]
            return np.asarray(item.pos, dtype=np.float64), np.asarray(item.quat, dtype=np.float64)
        pos = _to_numpy(ent.get_pos(), dtype=np.float64).reshape(-1, 3)
        quat = _to_numpy(ent.get_quat(), dtype=np.float64).reshape(-1, 4)
        idx = min(env_id, len(pos) - 1)
        return pos[idx].copy(), quat[idx].copy()

    def set_item_pose(self, name: str, pos, quat, env_id: int | None = None) -> None:
        p = np.asarray(pos, dtype=np.float32)
        q = np.asarray(quat, dtype=np.float32)
        if name in self.items:
            self.items[name].pos = p.tolist()
            self.items[name].quat = q.tolist()
        ent = self.item_entities.get(name)
        if ent is None:
            return
        if env_id is None or self.num_envs == 1:
            if hasattr(ent, "set_pos"):
                ent.set_pos(p)
            if hasattr(ent, "set_quat"):
                ent.set_quat(q)
            if hasattr(ent, "zero_all_dofs_velocity"):
                ent.zero_all_dofs_velocity()
        else:
            envs_idx = np.array([int(env_id)], dtype=np.int64)
            if hasattr(ent, "set_pos"):
                ent.set_pos(p.reshape(1, 3), envs_idx=envs_idx)
            if hasattr(ent, "set_quat"):
                ent.set_quat(q.reshape(1, 4), envs_idx=envs_idx)

    def render_camera(self, name: str, *, rgb: bool = True, depth: bool = False) -> tuple[np.ndarray | None, Any]:
        cam = self.camera_entities.get(name)
        if cam is None:
            raise KeyError(f"Camera {name!r} is not built in GenesisWorld")
        if self.cameras.get(name, {}).get("body"):
            self._apply_camera_transform(name)
        rendered = cam.render(rgb=rgb, depth=depth)
        if isinstance(rendered, tuple):
            rgb_arr = _to_numpy(rendered[0], dtype=np.uint8) if rgb and rendered[0] is not None else None
            depth_arr = _to_numpy(rendered[1], dtype=np.float32) if depth and len(rendered) > 1 else None
            return rgb_arr, depth_arr
        rgb_arr = _to_numpy(rendered, dtype=np.uint8) if rgb and rendered is not None else None
        return rgb_arr, None
