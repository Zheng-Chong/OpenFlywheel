"""Native LeRobot v3.0 exporter replacing the 10-layer ``XPolicyLab`` runtime monkey-patches in ``export.py``.

Reads HDF5 episodes in a **single** ``h5py.File`` open per episode (state, action, instruction, selected RGB cameras,
and optional 16-bit depth streams) and drives ``LeRobotDataset.create`` / ``add_frame`` / ``save_episode`` /
``finalize`` directly without mutating ``sys.argv`` or monkey-patching ``XPolicyLab``, ``LeRobotDataset.create``, or
``dataset.add_frame``.
"""

from __future__ import annotations

import fnmatch
import inspect
import json
from pathlib import Path
import random
import shutil
from typing import Any, Callable

import numpy as np
import yaml

try:
    from scripts.datagen import depth_video as _depth_video, export as _export_mod
except ImportError:  # direct script execution
    import depth_video as _depth_video  # type: ignore[no-redef]
    import export as _export_mod  # type: ignore[no-redef]

DEFAULT_IMAGE_HEIGHT = 480
DEFAULT_IMAGE_WIDTH = 640
DEFAULT_FPS = 50
DEFAULT_TOLERANCE_S = 0.0001
DEFAULT_VIDEO_CRF = 18
SUPPORTED_IMAGE_SIZES = ((480, 640), (240, 320))


def _split_pattern(pattern: str) -> tuple[str, str, str]:
    parts = pattern.split(".")
    if len(parts) != 3:
        raise ValueError(f"Pattern should be <dataset>.<task>.<env_cfg>, got: {pattern}")
    return parts[0], parts[1], parts[2]


def _match_name(name: str, pattern: str) -> bool:
    return pattern == "*" or fnmatch.fnmatchcase(name, pattern)


def discover_targets(data_root: Path, patterns: list[str]) -> list[tuple[str, str, str]]:
    """Return sorted unique ``(dataset, task, env_cfg)`` tuples matching ``patterns`` under ``data_root``."""
    data_root = Path(data_root)
    targets: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    if not data_root.exists():
        return targets

    for pattern in patterns:
        dataset_pat, task_pat, env_pat = _split_pattern(pattern)
        for dataset_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
            if not _match_name(dataset_dir.name, dataset_pat):
                continue
            for task_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
                if not _match_name(task_dir.name, task_pat):
                    continue
                for env_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
                    if not _match_name(env_dir.name, env_pat):
                        continue
                    if not (env_dir / "data").is_dir():
                        continue
                    target = (dataset_dir.name, task_dir.name, env_dir.name)
                    if target not in seen:
                        seen.add(target)
                        targets.append(target)
    return targets


def collect_target_files(
    data_root: Path,
    targets: list[tuple[str, str, str]],
) -> list[tuple[str, str, str, Path, list[Path]]]:
    """Collect sorted ``.hdf5`` / ``.h5`` files for each discovered target."""
    data_root = Path(data_root)
    out: list[tuple[str, str, str, Path, list[Path]]] = []
    for bench_name, task_name, env_cfg_type in targets:
        input_dir = data_root / bench_name / task_name / env_cfg_type / "data"
        files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".hdf5", ".h5"})
        out.append((bench_name, task_name, env_cfg_type, input_dir, files))
    return out


def _load_env_metadata(env_cfg_type: str, env_cfg_root: Path, robot_info_path: Path) -> tuple[str, dict, int]:
    cfg_path = Path(env_cfg_root) / f"{env_cfg_type}.yml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        env_cfg = yaml.safe_load(fh)
    robot_name = env_cfg["config"]["robot"]
    with Path(robot_info_path).open("r", encoding="utf-8") as fh:
        robot_info = json.load(fh)[robot_name]
    fps = int(env_cfg.get("observation", {}).get("collect_freq", DEFAULT_FPS))
    return robot_name, robot_info, fps


def _arm_dims_from_robot_info(robot_action_dim_info: dict) -> list[int]:
    arm_dims = robot_action_dim_info.get("arm_dim", [])
    ee_dims = robot_action_dim_info.get("ee_dim", [])
    return [int(arm_dim) + int(ee_dims[i] if i < len(ee_dims) else 0) for i, arm_dim in enumerate(arm_dims)]


def _build_arm_motor_names(per_arm_dims: list[int]) -> list[str]:
    if not per_arm_dims:
        raise ValueError("per_arm_dims is empty")
    if len(per_arm_dims) == 1:
        prefixes = ["arm"]
    elif len(per_arm_dims) == 2:
        prefixes = ["left", "right"]
    else:
        prefixes = [f"arm_{i}" for i in range(len(per_arm_dims))]
    motors: list[str] = []
    for prefix, total_dim in zip(prefixes, per_arm_dims):
        motors.extend(f"{prefix}_joint_{j}" for j in range(total_dim))
    return motors


def resolve_state_action_keys(
    state_keys: list[str] | tuple[str, ...] | None,
    action_keys: list[str] | tuple[str, ...] | None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return ``(state_keys, action_keys, extra_state_keys, extra_action_keys)`` validated against known body keys."""
    std = _export_mod.STANDARD_STATE_KEYS
    body_dims = _export_mod.BODY_STATE_DIMS
    ordered_state = list(state_keys) if state_keys else list(std)
    ordered_action = list(action_keys) if action_keys else list(ordered_state)
    extra_state = [k for k in ordered_state if k not in std]
    extra_action = [k for k in ordered_action if k not in std]
    unknown = [k for k in (*extra_state, *extra_action) if k not in body_dims]
    if unknown:
        raise ValueError(f"Unsupported extra state/action keys for LeRobot export: {unknown}")
    return ordered_state, ordered_action, extra_state, extra_action


def plan_target_metadata(
    targets: list[tuple[str, str, str]],
    *,
    env_cfg_root: Path,
    robot_info_path: Path,
    state_keys: list[str] | tuple[str, ...] | None = None,
    action_keys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Compute per-target arm dims, unified target dims, motor names, and max fps for state and action vectors."""
    ordered_state, ordered_action, extra_state, extra_action = resolve_state_action_keys(state_keys, action_keys)
    body_dims = _export_mod.BODY_STATE_DIMS
    body_motors = _export_mod.BODY_MOTOR_NAMES

    state_extra_dims = [body_dims[k] for k in extra_state]
    action_extra_dims = [body_dims[k] for k in extra_action]

    max_arm_dims: list[int] = []
    max_fps = 0
    by_target: dict[tuple[str, str, str], dict[str, Any]] = {}

    for target in targets:
        robot_name, robot_info, fps = _load_env_metadata(target[2], env_cfg_root, robot_info_path)
        arm_dims = _arm_dims_from_robot_info(robot_info)
        if len(max_arm_dims) < len(arm_dims):
            max_arm_dims.extend([0] * (len(arm_dims) - len(max_arm_dims)))
        for idx, dim in enumerate(arm_dims):
            max_arm_dims[idx] = max(max_arm_dims[idx], dim)
        max_fps = max(max_fps, fps)
        by_target[target] = {
            "robot_name": robot_name,
            "robot_action_dim_info": robot_info,
            "fps": fps,
            "arm_dims": arm_dims,
            "state_dims": [*arm_dims, *state_extra_dims],
            "action_dims": [*arm_dims, *action_extra_dims],
        }

    target_state_dims = [*max_arm_dims, *state_extra_dims]
    target_action_dims = [*max_arm_dims, *action_extra_dims]
    base_motors = _build_arm_motor_names(max_arm_dims)
    state_motors = [*base_motors, *(m for k in extra_state for m in body_motors[k])]
    action_motors = [*base_motors, *(m for k in extra_action for m in body_motors[k])]

    return {
        "by_target": by_target,
        "target_state_dims": target_state_dims,
        "target_action_dims": target_action_dims,
        "state_motors": state_motors,
        "action_motors": action_motors,
        "state_keys": ordered_state,
        "action_keys": ordered_action,
        "max_fps": max_fps or DEFAULT_FPS,
    }


def _ensure_2d_float32(array: Any, name: str) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} should be 2D, got shape {arr.shape}")
    return arr


def _concat_parts(group_data: dict[str, Any], keys: list[str], group_name: str) -> np.ndarray:
    valid_parts: list[np.ndarray] = []
    horizon: int | None = None
    for key in keys:
        h5_key = f"{key}s"
        val = group_data.get(h5_key)
        if val is None:
            continue
        arr = _ensure_2d_float32(val, f"{group_name}.{h5_key}")
        if horizon is None:
            horizon = arr.shape[0]
        elif arr.shape[0] != horizon:
            raise ValueError(f"{group_name}.{h5_key} horizon mismatch: expected {horizon}, got {arr.shape[0]}")
        valid_parts.append(arr)
    if not valid_parts:
        raise ValueError(f"Cannot find {group_name} data")
    return np.concatenate(valid_parts, axis=1)


def pad_state_to_target_dims(
    array: np.ndarray,
    current_dims: list[int],
    target_dims: list[int],
    name: str,
) -> np.ndarray:
    """Zero-pad each arm/body segment of ``array`` from ``current_dims`` to ``target_dims``."""
    arr = _ensure_2d_float32(array, name)
    expected_dim = sum(current_dims)
    if arr.shape[1] != expected_dim:
        raise ValueError(f"{name} dim mismatch: expected {expected_dim}, got {arr.shape[1]}")

    padded_parts: list[np.ndarray] = []
    start = 0
    for idx, target_dim in enumerate(target_dims):
        cur_dim = current_dims[idx] if idx < len(current_dims) else 0
        end = start + cur_dim
        part = arr[:, start:end] if cur_dim else np.zeros((arr.shape[0], 0), dtype=np.float32)
        start = end
        if target_dim > cur_dim:
            pad = np.zeros((arr.shape[0], target_dim - cur_dim), dtype=np.float32)
            part = np.concatenate([part, pad], axis=1)
        padded_parts.append(part)
    return np.concatenate(padded_parts, axis=1)


def _ensure_utf8_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, bytes):
        return [value.decode("utf-8")]
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _ensure_utf8_strings(value.item())
        return [str(x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else x) for x in value.tolist()]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_ensure_utf8_strings(item))
        return out
    return [str(value)]


def _choose_instruction(f: Any) -> str:
    for key in ("instruction", "instructions"):
        if key not in f:
            continue
        raw = _export_mod._decode_h5_text_or_json(f[key][()])
        strings = [s for s in _ensure_utf8_strings(raw) if s]
        if strings:
            return random.choice(strings)
    return ""


def _default_decode_fn() -> Callable[[Any], Any]:
    from XPolicyLab.utils.process_data import decode_image_bit

    return decode_image_bit


def _decode_rgb_frames(
    raw_val: Any, decode_fn: Callable[[Any], Any], image_height: int, image_width: int
) -> np.ndarray:
    frames = np.asarray(decode_fn(raw_val))
    if frames.ndim == 3:
        frames = frames[None, ...]
    if frames.ndim != 4:
        raise ValueError(f"Expected decoded frames with shape [T,H,W,3], got {frames.shape}")
    if frames.dtype != np.uint8:
        frames = frames.astype(np.uint8)
    if frames.shape[1:3] != (image_height, image_width):
        import cv2

        frames = np.stack(
            [cv2.resize(frame, (image_width, image_height), interpolation=cv2.INTER_LINEAR) for frame in frames],
            axis=0,
        )
    return frames


def load_episode_for_export(
    hdf5_path: Path,
    *,
    cam_map: dict[str, str],
    depth_map: dict[str, str] | None,
    state_keys: list[str],
    action_keys: list[str],
    current_state_dims: list[int],
    target_state_dims: list[int],
    current_action_dims: list[int],
    target_action_dims: list[int],
    image_height: int,
    image_width: int,
    decode_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Open ``hdf5_path`` once and extract state, action, instruction, RGB frames, and optional 16-bit depth."""
    import h5py

    if decode_fn is None:
        decode_fn = _default_decode_fn()

    depth_map = depth_map or {}
    with h5py.File(hdf5_path, "r") as f:
        state_grp = (
            {k: item[()] for k, item in f["state"].items() if isinstance(item, h5py.Dataset)}
            if "state" in f and isinstance(f["state"], h5py.Group)
            else {}
        )
        action_grp = (
            {k: item[()] for k, item in f["action"].items() if isinstance(item, h5py.Dataset)}
            if "action" in f and isinstance(f["action"], h5py.Group)
            else {}
        )
        state = _concat_parts(state_grp, state_keys, "state")
        action = _concat_parts(action_grp, action_keys, "action")
        if state.shape[0] != action.shape[0]:
            raise ValueError(f"state/action horizon mismatch: {state.shape} vs {action.shape}")
        state = pad_state_to_target_dims(state, current_state_dims, target_state_dims, "state")
        action = pad_state_to_target_dims(action, current_action_dims, target_action_dims, "action")

        instruction = _choose_instruction(f)
        if not instruction:
            raise ValueError("No instruction found")

        num_frames = state.shape[0]
        images: dict[str, np.ndarray] = {}
        for lr_cam, raw_cam in cam_map.items():
            h5_key = f"vision/{raw_cam}/colors"
            if h5_key in f and isinstance(f[h5_key], h5py.Dataset):
                arr = _decode_rgb_frames(f[h5_key][()], decode_fn, image_height, image_width)
                if len(arr) < num_frames:
                    raise ValueError(f"Camera '{lr_cam}' has {len(arr)} frames but the state sequence has {num_frames}")
                images[lr_cam] = arr
            else:
                images[lr_cam] = np.zeros((num_frames, image_height, image_width, 3), dtype=np.uint8)

        depths: dict[str, np.ndarray] = {}
        for lr_cam, raw_cam in depth_map.items():
            h5_key = f"vision/{raw_cam}/depths"
            if h5_key not in f:
                raise ValueError(f"{hdf5_path}: missing required depth stream {h5_key}")
            ds = f[h5_key]
            arr = _depth_video.read_hdf5_depth_uint16(
                ds,
                target_hw=(int(image_height), int(image_width)),
            )
            if len(arr) < num_frames:
                raise ValueError(
                    f"{hdf5_path}: depth stream for {lr_cam} has {len(arr)} frames, "
                    f"shorter than episode length {num_frames}"
                )
            depths[lr_cam] = arr

    return {
        "state": state,
        "action": action,
        "instruction": instruction,
        "images": images,
        "depths": depths,
    }


def build_features(
    state_motors: list[str],
    action_motors: list[str],
    cam_map: dict[str, str],
    depth_map: dict[str, str] | None,
    *,
    image_height: int,
    image_width: int,
    mode: str = "video",
    fps: int | float = 30,
) -> dict[str, dict[str, Any]]:
    """Build LeRobot v3.0 feature schema covering state, action, RGB cameras, and optional 16-bit FFV1 depth video."""
    features: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_motors),),
            "names": [state_motors],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_motors),),
            "names": [action_motors],
        },
    }
    for lr_cam in cam_map:
        features[f"observation.images.{lr_cam}"] = {
            "dtype": mode,
            "shape": (3, int(image_height), int(image_width)),
            "names": ["channels", "height", "width"],
        }
    for lr_cam in depth_map or {}:
        features[f"{_export_mod.DEPTH_FEATURE_PREFIX}{lr_cam}"] = _depth_video.build_depth_video_feature(
            int(image_height),
            int(image_width),
            fps=fps,
        )
    return features


def finalize_dataset(dataset: Any) -> None:
    """Stop image writers, close metadata writers, and flush LeRobot v3.0 Parquet footers."""
    if hasattr(dataset, "stop_image_writer"):
        dataset.stop_image_writer()
    meta = getattr(dataset, "meta", None)
    if meta is not None and hasattr(meta, "_close_writer"):
        meta._close_writer()
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    elif hasattr(dataset, "_close_writer"):
        dataset._close_writer()


class BzfLeRobotExporter:
    """Direct LeRobot v3.0 exporter without ``XPolicyLab`` runtime monkey-patching."""

    def __init__(
        self,
        *,
        data_root: Path,
        env_cfg_root: Path,
        robot_info_path: Path,
        lerobot_home: Path,
        lerobot_dataset_cls: Any = None,
        decode_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.env_cfg_root = Path(env_cfg_root)
        self.robot_info_path = Path(robot_info_path)
        self.lerobot_home = Path(lerobot_home)
        self._lerobot_dataset_cls = lerobot_dataset_cls
        self._decode_fn = decode_fn

    def _dataset_cls(self) -> Any:
        if self._lerobot_dataset_cls is not None:
            return self._lerobot_dataset_cls
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset

    def convert(
        self,
        pattern: str,
        repo_id: str,
        max_episode: int,
        *,
        cameras: list[str] | dict[str, str] | None = None,
        state_keys: list[str] | tuple[str, ...] | None = None,
        action_keys: list[str] | tuple[str, ...] | None = None,
        depth_cameras: list[str] | dict[str, str] | None = None,
        vcodec: str = _export_mod.DEFAULT_VCODEC,
        image_writer_processes: int = 0,
        image_writer_threads: int = 2,
        video_crf: int = DEFAULT_VIDEO_CRF,
        tolerance_s: float = DEFAULT_TOLERANCE_S,
        robot_type: str = "unified_robot",
    ) -> dict[str, Any]:
        targets = discover_targets(self.data_root, [pattern])
        if not targets:
            raise FileNotFoundError(f"No matching targets found: {[pattern]}")

        plan = plan_target_metadata(
            targets,
            env_cfg_root=self.env_cfg_root,
            robot_info_path=self.robot_info_path,
            state_keys=state_keys,
            action_keys=action_keys,
        )
        target_inputs = collect_target_files(self.data_root, targets)

        cam_map = _export_mod.camera_map(cameras)
        depth_map = _export_mod.camera_map(depth_cameras) if depth_cameras else {}
        camera_candidates = {lr_cam: [("vision", raw_cam, "colors")] for lr_cam, raw_cam in cam_map.items()}
        decode_fn = self._decode_fn or _default_decode_fn()

        image_height, image_width = _export_mod._probe_raw_image_hw_fast(
            target_inputs,
            camera_candidates,
            decode_fn,
            (DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH),
        )
        if (image_height, image_width) not in SUPPORTED_IMAGE_SIZES:
            supported = ", ".join(f"{h}x{w}" for h, w in SUPPORTED_IMAGE_SIZES)
            print(f"[warn] Using image size {image_height}x{image_width}; commonly tested sizes are: {supported}")

        _depth_video.install_lerobot_depth_video_patch()
        full_features = build_features(
            plan["state_motors"],
            plan["action_motors"],
            cam_map,
            depth_map,
            image_height=image_height,
            image_width=image_width,
            mode="video",
            fps=plan["max_fps"],
        )
        # Pass only RGB video features to LeRobotDataset.create() so upstream StreamingVideoEncoder encodes RGB .mp4
        # only, while Ffv1DepthChapterWriter writes lossless 16-bit gray16le FFV1 .mkv chapters directly under videos/.
        rgb_features = build_features(
            plan["state_motors"],
            plan["action_motors"],
            cam_map,
            None,
            image_height=image_height,
            image_width=image_width,
            mode="video",
            fps=plan["max_fps"],
        )

        dataset_root = self.lerobot_home / repo_id
        if dataset_root.exists():
            shutil.rmtree(dataset_root)

        # LeRobot 0.4.4's create() validates vcodec against libsvtav1 / h264_nvenc; av1_nvenc is mapped inside av.open.
        vcodec_for_create = "h264_nvenc" if vcodec == "h264_nvenc" else "libsvtav1"
        create_fn = self._dataset_cls().create
        create_params = inspect.signature(create_fn).parameters
        extra_create_kw: dict[str, Any] = {}
        if "root" in create_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in create_params.values()):
            extra_create_kw["root"] = dataset_root
        dataset = create_fn(
            repo_id=repo_id,
            fps=plan["max_fps"],
            robot_type=robot_type,
            features=rgb_features,
            use_videos=True,
            tolerance_s=tolerance_s,
            image_writer_processes=int(image_writer_processes),
            image_writer_threads=int(image_writer_threads),
            streaming_encoding=True,
            video_backend=None,
            vcodec=vcodec_for_create,
            **extra_create_kw,
        )
        streaming_encoder = getattr(dataset, "_streaming_encoder", None)
        if streaming_encoder is None:
            raise RuntimeError(
                "Video CRF override requires LeRobot streaming_encoding=True, but no streaming encoder was initialized."
            )
        streaming_encoder.crf = video_crf

        depth_writer = (
            _depth_video.Ffv1DepthChapterWriter(
                dataset_root,
                list(depth_map.keys()),
                fps=plan["max_fps"],
                height=image_height,
                width=image_width,
            )
            if depth_map
            else None
        )

        failures: list[tuple[str, str]] = []
        total_success = 0
        total_files = 0
        try:
            for bench_name, task_name, env_cfg_type, input_dir, input_files in target_inputs:
                task_success = 0
                if not input_files:
                    failures.append((str(input_dir), "No .hdf5 or .h5 files found"))
                    continue
                tmeta = plan["by_target"][(bench_name, task_name, env_cfg_type)]
                for input_path in input_files:
                    total_files += 1
                    if task_success >= max_episode:
                        print(f"Reached max_episode={max_episode} for {bench_name}/{task_name}/{env_cfg_type}")
                        break
                    try:
                        ep = load_episode_for_export(
                            input_path,
                            cam_map=cam_map,
                            depth_map=depth_map,
                            state_keys=plan["state_keys"],
                            action_keys=plan["action_keys"],
                            current_state_dims=tmeta["state_dims"],
                            target_state_dims=plan["target_state_dims"],
                            current_action_dims=tmeta["action_dims"],
                            target_action_dims=plan["target_action_dims"],
                            image_height=image_height,
                            image_width=image_width,
                            decode_fn=decode_fn,
                        )
                        num_frames = ep["state"].shape[0]
                        for idx in range(num_frames):
                            frame: dict[str, Any] = {
                                "observation.state": ep["state"][idx],
                                "action": ep["action"][idx],
                                "task": ep["instruction"],
                            }
                            for lr_cam, rgb_arr in ep["images"].items():
                                frame[f"observation.images.{lr_cam}"] = rgb_arr[idx]
                            dataset.add_frame(frame)
                        dataset.save_episode()
                        if depth_writer is not None:
                            depth_writer.add_episode(ep["depths"], num_frames)
                        task_success += 1
                        total_success += 1
                    except Exception as exc:
                        print(exc)
                        failures.append((str(input_path), str(exc)))
        finally:
            finalize_dataset(dataset)
            if depth_writer is not None and total_success > 0:
                depth_writer.finalize_metadata()
                if isinstance(getattr(dataset, "features", None), dict):
                    dataset.features.update(full_features)

        print(f"Converted {total_success}/{total_files} files to {dataset_root}")
        if failures:
            print("Failed files:")
            for file_path, reason in failures:
                print(f"  - {file_path}: {reason}")
        return {
            "repo_id": repo_id,
            "output": dataset_root,
            "converted": total_success,
            "total": total_files,
            "failures": failures,
            "image_hw": (image_height, image_width),
            "fps": plan["max_fps"],
            "state_dims": plan["target_state_dims"],
            "action_dims": plan["target_action_dims"],
        }


def convert_native(
    pattern: str,
    name: str,
    episodes: int,
    output: Path,
    *,
    data_root: Path,
    env_cfg_root: Path,
    robot_info_path: Path,
    cameras: list[str] | dict[str, str] | None = None,
    state_keys: list[str] | tuple[str, ...] | None = None,
    action_keys: list[str] | tuple[str, ...] | None = None,
    depth_cameras: list[str] | dict[str, str] | None = None,
    vcodec: str = _export_mod.DEFAULT_VCODEC,
    image_writer_processes: int = 0,
    image_writer_threads: int = 2,
    lerobot_dataset_cls: Any = None,
    decode_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint called by ``export.convert()``."""
    exporter = BzfLeRobotExporter(
        data_root=data_root,
        env_cfg_root=env_cfg_root,
        robot_info_path=robot_info_path,
        lerobot_home=output,
        lerobot_dataset_cls=lerobot_dataset_cls,
        decode_fn=decode_fn,
    )
    return exporter.convert(
        pattern=pattern,
        repo_id=name,
        max_episode=episodes,
        cameras=cameras,
        state_keys=state_keys,
        action_keys=action_keys,
        depth_cameras=depth_cameras,
        vcodec=vcodec,
        image_writer_processes=image_writer_processes,
        image_writer_threads=image_writer_threads,
    )
