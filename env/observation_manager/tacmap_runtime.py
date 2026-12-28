"""Runtime Sharpa official TacMap depth sensor integration for ObsManager.

Wraps the pinned official Sharpa TacMap implementation via ``scripts/dexhands/tacmap_adapter.py``
to populate ``obs[env_idx]["official_tacmap_depth"]`` alongside (and strictly separate from)
``obs[env_idx]["tactile_contact"]`` (PhysX native normal contact forces in N).

Depth values are geometric penetration depths in metres (``float32``) and vendor ``uint8`` encodings;
they are never converted to Newtons.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_VENDOR_DIRS = (
    str(_REPO_ROOT / "third_party" / "sharpa-tacmap"),
    "/shared/opt/sharpa-tacmap",
    "/opt/sharpa-tacmap",
)
DEFAULT_MAPS_DIRS = (
    str(_REPO_ROOT / "third_party" / "sharpa-tacmap-maps"),
    "/shared/opt/sharpa-tacmap-maps",
    "/opt/sharpa-tacmap-maps",
)
SHARPA_SE_MODEL = "g1d_sharpa_wave_w01_se"
SHARPA_MODELS = frozenset({"g1d_sharpa_wave", SHARPA_SE_MODEL})
TACMAP_RESOLUTION = 240

_EXCLUDED_PATH_TOKENS = (
    "visual_led",
    "vbts_",
    "sky",
    "dome",
    "ceiling",
    "wall",
    "room",
    "background",
    "camera",
    "light",
    "shadow",
    "decal",
    "label",
    "cursor",
    "marker",
)


def _env_flag(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be boolean-like (0/1/true/false), got {raw!r}")


def is_sharpa_se_robot(robot_manager: Any) -> bool:
    """Return True if any target robot in ``robot_manager`` is ``g1d_sharpa_wave_w01_se``."""
    if robot_manager is None:
        return False
    for robot in getattr(robot_manager, "robot_list", ()):
        if getattr(robot, "type", None) != "target":
            continue
        if getattr(robot, "robot_name", None) == SHARPA_SE_MODEL:
            return True
    return False


def has_sharpa_elastomer_robot(robot_manager: Any) -> bool:
    """Return True if any target robot is a Sharpa Wave model with elastomer tactile links."""
    if robot_manager is None:
        return False
    for robot in getattr(robot_manager, "robot_list", ()):
        if getattr(robot, "type", None) != "target":
            continue
        links = getattr(robot, "tactile_contact_links", None)
        if links and getattr(robot, "robot_name", None) in SHARPA_MODELS:
            return True
    return False


def should_enable_tacmap(robot_manager: Any, *, collect_tactile: bool) -> bool:
    """Decide whether runtime Sharpa TacMap should be initialized and captured."""
    if not collect_tactile:
        return False
    override = _env_flag("OFW_COLLECT_TACMAP")
    if override is not None:
        return override and has_sharpa_elastomer_robot(robot_manager)
    # Default ON for all Sharpa SE robots.
    return is_sharpa_se_robot(robot_manager) and has_sharpa_elastomer_robot(robot_manager)


def resolve_tacmap_paths(
    vendor_dir: str | Path | None = None,
    maps_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Locate pinned ``sharpa-tacmap`` vendor code and CAD-projected ``4F/TH`` map directory."""
    v_cand = [vendor_dir] if vendor_dir else []
    env_v = os.environ.get("OFW_TACMAP_VENDOR_DIR", "").strip()
    if env_v:
        v_cand.append(env_v)
    v_cand.extend(DEFAULT_VENDOR_DIRS)

    m_cand = [maps_dir] if maps_dir else []
    env_m = os.environ.get("OFW_TACMAP_MAPS_DIR", "").strip()
    if env_m:
        m_cand.append(env_m)
    m_cand.extend(DEFAULT_MAPS_DIRS)

    resolved_v = None
    for c in v_cand:
        if not c:
            continue
        p = Path(c)
        if (p / "tacmap_sensor" / "sharpa_tacmap_vbts.py").is_file():
            resolved_v = p
            break

    resolved_m = None
    for c in m_cand:
        if not c:
            continue
        p = Path(c)
        if all((p / f"{k}_{f}.npy").is_file() for k in ("4F", "TH") for f in ("points_mm", "normals")):
            resolved_m = p
            break

    if resolved_v is None:
        raise FileNotFoundError(
            "Sharpa TacMap vendor directory not found (checked OFW_TACMAP_VENDOR_DIR and "
            f"{list(DEFAULT_VENDOR_DIRS)}). Expected tacmap_sensor/sharpa_tacmap_vbts.py."
        )
    if resolved_m is None:
        raise FileNotFoundError(
            "Sharpa TacMap CAD maps directory not found (checked OFW_TACMAP_MAPS_DIR and "
            f"{list(DEFAULT_MAPS_DIRS)}). Expected 4F/TH points_mm.npy and normals.npy."
        )
    return resolved_v, resolved_m


def ordered_elastomer_channels(robot_manager: Any) -> list[dict[str, Any]]:
    """Return elastomer tactile channels sorted by ``gripper_name`` to match ``TactileRecorder._extract_physx``."""
    entries: list[dict[str, Any]] = []
    robot_idx = 0
    use_scene_cfg = getattr(robot_manager, "use_scene_cfg", None)
    for idx, robot in enumerate(getattr(robot_manager, "robot_list", ())):
        if use_scene_cfg is not None:
            if not use_scene_cfg[idx]:
                scene_name = f"robot{robot_idx - 1}"
            else:
                scene_name = f"robot{robot_idx}"
                robot_idx += 1
        else:
            scene_name = f"robot{idx}"
        if getattr(robot, "type", None) != "target":
            continue
        links = getattr(robot, "tactile_contact_links", None)
        if not links or getattr(robot, "robot_name", None) not in SHARPA_MODELS:
            continue
        entries.append(
            {
                "gripper_name": str(robot.gripper_name),
                "scene_name": scene_name,
                "links": list(links),
            }
        )
    entries.sort(key=lambda e: e["gripper_name"])
    channels: list[dict[str, Any]] = []
    for entry in entries:
        for ch_idx, link_name in enumerate(entry["links"]):
            kind = "TH" if "thumb" in link_name.lower() else "4F"
            channels.append(
                {
                    "gripper_name": entry["gripper_name"],
                    "scene_name": entry["scene_name"],
                    "link_name": link_name,
                    "kind": kind,
                    "local_index": ch_idx,
                }
            )
    return channels


def discover_target_mesh_exprs(stage: Any, env_idx: int = 0, *, exclude_prefixes: tuple[str, ...] = ()) -> list[str]:
    """Discover contactable object/surface USD Mesh prim paths under ``/World/envs/env_{env_idx}``."""
    env_override = os.environ.get("OFW_TACMAP_TARGET_REGEX", "").strip()
    if env_override:
        return [x.strip() for x in env_override.split(",") if x.strip()]

    root_path = f"/World/envs/env_{env_idx}"
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim or not root_prim.IsValid():
        return []

    from pxr import Usd, UsdGeom, UsdPhysics

    result: list[str] = []
    seen: set[str] = set()
    robot_prefix = f"{root_path}/robot"
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsValid() or not prim.IsActive():
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if path.startswith(robot_prefix):
            continue
        if any(path.startswith(pref) for pref in exclude_prefixes):
            continue
        low = path.lower()
        if any(tok in low for tok in _EXCLUDED_PATH_TOKENS):
            continue
        # Require non-empty mesh geometry.
        mesh = UsdGeom.Mesh(prim)
        pts_attr = mesh.GetPointsAttr()
        if pts_attr is None:
            continue
        pts = pts_attr.Get()
        if not pts or len(pts) < 3:
            continue
        # Keep meshes that are either collision-enabled themselves or sit under a collision/rigidbody prim.
        has_physics = False
        cur = prim
        while cur and cur.IsValid() and str(cur.GetPath()).startswith(root_path):
            if cur.HasAPI(UsdPhysics.CollisionAPI) or cur.HasAPI(UsdPhysics.RigidBodyAPI):
                has_physics = True
                break
            cur = cur.GetParent()
        if not has_physics:
            continue
        if path not in seen:
            seen.add(path)
            result.append(path)
    result.sort()
    return result


def channel_contact_active(obs_env: Mapping[str, Any], gripper_name: str, local_index: int, eps_n: float = 0.0) -> bool:
    """Return True if the finger's PhysX normal force vector magnitude exceeds ``eps_n``."""
    tc = obs_env.get("tactile_contact")
    if not isinstance(tc, Mapping):
        return False
    entry = tc.get(gripper_name)
    if not isinstance(entry, Mapping):
        return False
    forces = entry.get("normal_force_world_N")
    if forces is None:
        return False
    arr = np.asarray(forces, dtype=np.float32)
    if arr.ndim != 2 or local_index >= arr.shape[0] or arr.shape[1] != 3:
        return False
    return float(np.linalg.norm(arr[local_index])) > eps_n


class SharpaTacmapRuntime:
    """Manages pinned official Sharpa TacMap sensors inside ``ObsManager``."""

    def __init__(
        self,
        env: Any,
        robot_manager: Any,
        *,
        vendor_dir: str | Path | None = None,
        maps_dir: str | Path | None = None,
        force_all_rays: bool | None = None,
        contact_eps_n: float = 0.0,
    ):
        self.env = env
        self.robot_manager = robot_manager
        self.vendor_dir, self.maps_dir = resolve_tacmap_paths(vendor_dir, maps_dir)
        self.channels = ordered_elastomer_channels(robot_manager)
        if not self.channels:
            raise ValueError("No Sharpa elastomer channels found for SharpaTacmapRuntime")
        self.link_names = [c["link_name"] for c in self.channels]
        env_force = _env_flag("OFW_TACMAP_FORCE_ALL")
        self.force_all_rays = bool(env_force) if force_all_rays is None else bool(force_all_rays)
        self.contact_eps_n = float(contact_eps_n)
        self._num_envs = int(getattr(robot_manager, "num_envs", 1))
        self._sensors_by_env: dict[int, list[Any]] = {}
        self._target_exprs_by_env: dict[int, tuple[str, ...]] = {}
        self._tacmap_cls = None
        self._tacmap_cfg_cls = None
        self._zero_m = np.zeros((len(self.channels), TACMAP_RESOLUTION, TACMAP_RESOLUTION), dtype=np.float32)
        self._zero_u8 = np.zeros((len(self.channels), TACMAP_RESOLUTION, TACMAP_RESOLUTION), dtype=np.uint8)
        self._init_error: str | None = None
        self._load_vendor()
        self._build_all_envs()

    def _load_vendor(self) -> None:
        try:
            from scripts.dexhands.tacmap_adapter import load_vendor
        except ImportError:
            import importlib.util

            adapter_candidates = (
                Path(__file__).resolve().parent / "tacmap_adapter.py",
                Path("/shared/opt/sharpa-tacmap-sdk/tacmap_adapter.py"),
            )
            adapter_path = next((p for p in adapter_candidates if p.is_file()), None)
            if adapter_path is None:
                raise
            spec = importlib.util.spec_from_file_location("_ofw_tacmap_adapter", adapter_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            load_vendor = mod.load_vendor

        self._tacmap_cls, self._tacmap_cfg_cls = load_vendor(self.vendor_dir)

    def _stage(self):
        sim = getattr(self.env, "sim", None)
        if sim is not None and getattr(sim, "stage", None) is not None:
            return sim.stage
        import omni.usd

        return omni.usd.get_context().get_stage()

    def _build_env_sensors(self, env_idx: int) -> None:
        stage = self._stage()
        target_exprs = discover_target_mesh_exprs(stage, env_idx=env_idx)
        self._target_exprs_by_env[env_idx] = tuple(target_exprs)
        if not target_exprs:
            self._sensors_by_env[env_idx] = []
            return

        from isaaclab.sensors.ray_caster import patterns

        cfg_cls = self._tacmap_cfg_cls
        tac_cls = self._tacmap_cls
        sensors: list[Any] = []
        target_cfgs = [cfg_cls.RaycastTargetCfg(prim_expr=expr) for expr in target_exprs]
        for ch in self.channels:
            pad_path = f"/World/envs/env_{env_idx}/{ch['scene_name']}/{ch['link_name']}"
            kind = ch["kind"]
            sensor_cfg = cfg_cls(
                prim_path=pad_path,
                mesh_prim_paths=list(target_cfgs),
                update_period=0.0,
                pattern_cfg=patterns.GridPatternCfg(resolution=0.01, size=(0.5, 0.5)),
                offset=cfg_cls.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
                data_types=["distance_along_normal"],
                points_npy=str(self.maps_dir / f"{kind}_points_mm.npy"),
                normals_npy=str(self.maps_dir / f"{kind}_normals.npy"),
                resolution_step=1,
                correction_scale=1e-3,
                max_distance=0.015,
            )
            sensor = tac_cls(sensor_cfg)
            if hasattr(sensor, "_initialize_impl"):
                try:
                    sensor._initialize_impl()
                    sensor._is_initialized = True
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to initialize Sharpa TacMap sensor for {pad_path} (targets={len(target_exprs)}): {exc}"
                    ) from exc
            sensors.append(sensor)
        self._sensors_by_env[env_idx] = sensors

    def _build_all_envs(self) -> None:
        for env_idx in range(self._num_envs):
            self._build_env_sensors(env_idx)

    def reset(self, env_ids=None) -> None:
        ids = range(self._num_envs) if env_ids is None else env_ids
        stage = self._stage()
        for env_idx in ids:
            current_exprs = tuple(discover_target_mesh_exprs(stage, env_idx=env_idx))
            if current_exprs != self._target_exprs_by_env.get(env_idx):
                self._build_env_sensors(env_idx)
                continue
            for sensor in self._sensors_by_env.get(env_idx, ()):
                if hasattr(sensor, "reset"):
                    sensor.reset()

    def capture(self, obs: dict[int, dict[str, Any]], env_idx_list) -> None:
        """Populate ``obs[env_idx]["official_tacmap_depth"]`` for each requested environment."""
        num_ch = len(self.channels)
        for env_idx in env_idx_list:
            obs_env = obs[env_idx]
            sensors = self._sensors_by_env.get(env_idx)
            if not sensors:
                obs_env["official_tacmap_depth"] = {
                    "link_names": list(self.link_names),
                    "depth_m": self._zero_m.copy(),
                    "depth_uint8": self._zero_u8.copy(),
                }
                continue

            depth_m = np.zeros((num_ch, TACMAP_RESOLUTION, TACMAP_RESOLUTION), dtype=np.float32)
            depth_u8 = np.zeros((num_ch, TACMAP_RESOLUTION, TACMAP_RESOLUTION), dtype=np.uint8)
            for i, (ch, sensor) in enumerate(zip(self.channels, sensors)):
                if not self.force_all_rays and not channel_contact_active(
                    obs_env, ch["gripper_name"], ch["local_index"], self.contact_eps_n
                ):
                    continue
                sensor.update(0.0, force_recompute=True)
                raw_m = sensor.metric_depth()[0].reshape(TACMAP_RESOLUTION, TACMAP_RESOLUTION).detach().cpu().numpy()
                raw_u8 = (
                    sensor.data.output["distance_along_normal"][0]
                    .reshape(TACMAP_RESOLUTION, TACMAP_RESOLUTION)
                    .detach()
                    .cpu()
                    .numpy()
                )
                np.maximum(raw_m, 0.0, out=raw_m)
                depth_m[i] = np.nan_to_num(raw_m, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
                depth_u8[i] = raw_u8.astype(np.uint8, copy=False)

            obs_env["official_tacmap_depth"] = {
                "link_names": list(self.link_names),
                "depth_m": depth_m,
                "depth_uint8": depth_u8,
            }
