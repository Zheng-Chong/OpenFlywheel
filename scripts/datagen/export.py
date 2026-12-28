"""Release accepted episodes as a LeRobot v3.0 dataset through XPolicyLab's official converter
(XPolicyLab/scripts/transform_lerobot_v30_format.py), verify it with the LeRobot loader and write the dataset card.

Run in the LeRobot env (lerobot==0.4.4 and h5py), repo root; nothing is uploaded:
    python scripts/datagen/export.py --run output/datagen/office-beans-v3 --episodes 100 --name g1d_office_beans_v3
Takes the first --episodes accepted episodes with distinct layouts (planned object poses) of the --run batches in
order (repeat --run for batches of other hosts or scenes), stages them as data/<name>/<task>/<env_cfg>/data/*.hdf5
(the converter's input; one folder per env config, converted in name order), converts into <first run>/lerobot/<name>,
then checks every episode's length, instruction, and first and last frame against its HDF5 (--shards N: N converters
on contiguous slices in parallel, joined by LeRobot's aggregate_datasets, for thousands of episodes). Fails instead of
shipping fewer or unverified episodes. Run scripts/datagen/audit.py on the result next.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import gc
import importlib.util
import inspect
import io
import json
import multiprocessing
import os
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.datagen import depth_video, imaging_quality, twitch  # noqa: E402

CONVERTER = ROOT / "XPolicyLab/scripts/transform_lerobot_v30_format.py"
CAMERAS = {"cam_high": "cam_head", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
RAW_TO_LEROBOT_CAMERA = {
    "cam_head": "cam_high",
    "cam_head_right": "cam_high_right",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}
STANDARD_STATE_KEYS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
)
BODY_STATE_DIMS = {"waist_joint_state": 2, "lift_joint_state": 1, "base_velocity": 2, "base_pose": 3}
BODY_MOTOR_NAMES = {
    "waist_joint_state": ("waist_yaw", "waist_pitch"),
    "lift_joint_state": ("lift_height",),
    "base_velocity": ("base_vx", "base_vyaw"),
    "base_pose": ("base_x", "base_y", "base_yaw"),
}
NATIVE_WHOLEBODY_STATE_KEYS = (*STANDARD_STATE_KEYS, "waist_joint_state", "lift_joint_state")
TACTILE_PHYSX_GROUP = "tactile/physx_elastomer_force"
TACTILE_TACMAP_GROUP = "tactile/official_tacmap_depth"
DEPTH_FEATURE_PREFIX = "observation.depth."
DEPTH_SCALE_MM = 1000.0
DEPTH_MAX_MM = 65535
_PHYSX_FORBIDDEN_DEPTH_KEYS = frozenset({"depth", "depth_m", "depth_uint8"})
_TACMAP_FORBIDDEN_FORCE_KEYS = frozenset({"force", "force_n", "force_world_n", "force_norm_n", "normal_force_world_N"})
SAME = ("task", "plugin", "acceptance_version", "physics_dt", "fps", "cameras", "state_keys", "action_keys", "expert")
DEFAULT_AV1_PRESET = 8  # LeRobot defaults to SVT-AV1 preset 12, which adds lone 16x16 dark squares on fast wrist cams
DEFAULT_VCODEC = "libsvtav1"
SUPPORTED_VCODECS = ("libsvtav1", "av1_nvenc", "h264_nvenc")
DEFAULT_NVENC_PRESET = "p4"
MAX_AUTO_AV1_THREADS = 4
DEFAULT_DEPTH_PNG_COMPRESS_LEVEL = 1  # lossless zlib level 1 (~4x faster than Pillow default level 6 on 16-bit depth)
_DEPTH_PIL_MODES = frozenset({"I;16", "I;16B", "I;16L", "I;16N"})
DEFAULT_VERIFY_FRAMES = 5
_CHECK_RAW_PARALLEL_THRESHOLD = 8
_VERIFY_PARALLEL_THRESHOLD = 8
_WORKER_BLAS_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
BLOCK_SIZE = 16
BLOCK_TOLERANCE = 35.0  # max 16x16-block mean abs diff (0-255); normal CRF 18 stays < 8, dark-block artifacts hit 40+


def camera_map(cameras=None):
    """Map LeRobot image feature key -> raw HDF5 vision/<cam>/colors key for `cameras`."""
    if not cameras:
        return dict(CAMERAS)
    mapping = {}
    for raw_cam in cameras:
        key = RAW_TO_LEROBOT_CAMERA.get(raw_cam, raw_cam)
        if key in mapping:
            raise ValueError(f"Duplicate LeRobot camera key {key!r} for raw cameras {cameras}")
        mapping[key] = raw_cam
    return mapping


def depth_m_to_uint16_mm(depth_m, *, target_hw=None):
    """Convert metric depth (float32 metres, 2D HxW or 3D TxHxW) to lossless uint16 millimetres (0..65535).

    Non-finite or negative pixels map to 0 (invalid depth). Optional spatial resize uses nearest-neighbor
    interpolation so object depth edges never get smeared into flying pixels. If `depth_m` is already `uint16`
    (millimetres), values are preserved directly without re-scaling.
    """
    raw = np.asarray(depth_m)
    if raw.ndim not in (2, 3):
        raise ValueError(f"Depth array must be 2D (H, W) or 3D (T, H, W), got shape {raw.shape}")
    if raw.dtype == np.uint16:
        mm = np.array(raw, dtype=np.uint16, copy=True)
    else:
        arr = np.asarray(raw, dtype=np.float32)
        valid = np.isfinite(arr) & (arr > 0.0)
        mm = np.zeros(arr.shape, dtype=np.uint16)
        if np.any(valid):
            scaled = np.rint(arr[valid] * DEPTH_SCALE_MM)
            mm[valid] = np.clip(scaled, 0.0, float(DEPTH_MAX_MM)).astype(np.uint16)
    if target_hw is not None:
        th, tw = int(target_hw[0]), int(target_hw[1])
        cur_hw = mm.shape[-2:]
        if cur_hw != (th, tw):
            from PIL import Image

            resample = getattr(getattr(Image, "Resampling", Image), "NEAREST")
            if mm.ndim == 2:
                mm = np.asarray(Image.fromarray(mm).resize((tw, th), resample=resample), dtype=np.uint16)
            else:
                mm = np.stack(
                    [
                        np.asarray(Image.fromarray(frame).resize((tw, th), resample=resample), dtype=np.uint16)
                        for frame in mm
                    ],
                    axis=0,
                )
    return mm


def depth_hdf5_to_uint16_mm(depth_arr, *, unit=None, target_hw=None):
    """Convert raw HDF5 depth (either native `uint16` mm or legacy `float32` m) to `uint16` mm."""
    raw = np.asarray(depth_arr)
    if unit == "mm":
        if raw.dtype != np.uint16:
            raise ValueError(f"Depth dataset with unit 'mm' must be uint16, got {raw.dtype}")
        return depth_m_to_uint16_mm(raw, target_hw=target_hw)
    if unit == "m":
        if not np.issubdtype(raw.dtype, np.floating):
            raise ValueError(f"Depth dataset with unit 'm' must be floating, got {raw.dtype}")
        return depth_m_to_uint16_mm(raw, target_hw=target_hw)
    return depth_m_to_uint16_mm(raw, target_hw=target_hw)


def depth_uint16_to_pil(depth_u16):
    """Wrap a 2D (H, W) uint16 millimetre depth map as a lossless 16-bit PIL Image (mode 'I;16')."""
    from PIL import Image

    arr = np.asarray(depth_u16)
    if arr.ndim != 2 or arr.dtype != np.uint16:
        raise ValueError(f"Expected 2D uint16 depth map, got shape={arr.shape}, dtype={arr.dtype}")
    return Image.fromarray(arr)


def decode_lerobot_depth_uint16(value):
    """Decode a LeRobot v3 depth frame (PIL 'I;16', torch.int16 bit-view, or uint16 array) back to 2D uint16 mm."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        arr = value.numpy()
    else:
        arr = np.asarray(value)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Decoded LeRobot depth must be 2D (or single-channel 3D), got shape {arr.shape}")
    if arr.dtype == np.uint16:
        return arr
    if arr.dtype == np.int16:
        # torchvision/LeRobot 0.4.4 decodes 16-bit PNGs ('I;16') into torch.int16 via bit reinterpretation.
        return arr.view(np.uint16)
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, DEPTH_MAX_MM).astype(np.uint16)
    raise ValueError(f"Unexpected LeRobot depth dtype {arr.dtype}; expected uint16/int16 lossless PNG")


def depth_cameras_from_chosen(chosen, *, require_depth=True):
    """Resolve the ordered raw depth cameras shared across `chosen`, enforcing full coverage when `require_depth`."""
    q0 = chosen[0][1]
    depth_meta = q0.get("depth")
    recorded_cams = list(q0.get("cameras") or CAMERAS.values())
    if not depth_meta:
        if require_depth:
            raise ValueError(
                "Episodes lack depth metadata (`quality['depth']`). All new datasets must be collected with depth "
                "rendering enabled; pass --allow-no-depth only when exporting legacy RGB-only HDF5 runs."
            )
        return []
    depth_cams = list(depth_meta.get("cameras") or ())
    if not depth_cams:
        raise ValueError("Depth metadata declares no cameras")
    if require_depth:
        missing = [c for c in recorded_cams if c not in set(depth_cams)]
        if missing:
            raise ValueError(
                f"Depth streams {depth_cams} do not cover all recorded cameras {recorded_cams} (missing {missing}); "
                "pass --allow-no-depth only for legacy partial-depth runs."
            )
    return depth_cams


def action_keys_of(quality):
    """Ordered action keys for a sidecar (falls back to `state_keys` for symmetric legacy sidecars)."""
    return list(quality.get("action_keys") or quality.get("state_keys") or STANDARD_STATE_KEYS)


def patch_depth_png_compress_level(compress_level=DEFAULT_DEPTH_PNG_COMPRESS_LEVEL):
    """Configure Pillow to encode 16-bit depth PNGs with lossless fast zlib compression (default level 1).

    Re-patching wraps Pillow's original ``Image.Image.save`` rather than nesting wrappers. Passing ``None`` restores
    Pillow's original ``save`` if previously patched. Non-16-bit images and callers passing an explicit
    ``compress_level`` are unaffected.
    """
    from PIL import Image

    if compress_level is None:
        orig_save = getattr(Image.Image, "_ofw_orig_save", None)
        if orig_save is not None:
            Image.Image.save = orig_save
        return
    level = int(compress_level)
    if not 0 <= level <= 9:
        raise ValueError(f"depth PNG compress_level must be in 0..9, got {compress_level!r}")

    if getattr(Image.Image, "_ofw_orig_save", None) is None:
        Image.Image._ofw_orig_save = Image.Image.save
    orig_save = Image.Image._ofw_orig_save

    def fast_depth_png_save(self, fp, format=None, **params):
        # LeRobot 0.4.4 explicitly passes compress_level=6 for dtype=="image" features;
        # override params["compress_level"] for 16-bit depth PNGs.
        if self.mode in _DEPTH_PIL_MODES:
            is_png = (isinstance(format, str) and format.upper() == "PNG") or (
                format is None and isinstance(fp, str | os.PathLike) and str(fp).lower().endswith(".png")
            )
            if is_png:
                params["compress_level"] = level
        return orig_save(self, fp, format=format, **params)

    Image.Image.save = fast_depth_png_save


def _decode_h5_text_or_json(val):
    """Match XPolicyLab's ``load_xspark_v1`` UTF-8/JSON decoding for instruction datasets."""
    if isinstance(val, bytes | np.bytes_):
        try:
            decoded_str = val.decode("utf-8")
            try:
                return json.loads(decoded_str)
            except json.JSONDecodeError:
                return decoded_str
        except Exception:
            return val
    if isinstance(val, np.ndarray) and val.dtype.kind in ("S", "U", "O"):
        try:
            val_item = val.item() if val.size == 1 else val
            if isinstance(val_item, bytes | np.bytes_):
                decoded_str = val_item.decode("utf-8")
            elif isinstance(val_item, str):
                decoded_str = val_item
            else:
                return val
            try:
                return json.loads(decoded_str)
            except json.JSONDecodeError:
                return decoded_str
        except Exception:
            return val
    return val


def load_hdf5_selective(hdf5_path, *, camera_candidates, decode_images=True, decode_fn=None):
    """Load only the HDF5 datasets needed for LeRobot conversion (state, action, instruction, selected RGB cameras).

    Avoids decompressing heavy side streams (``vision/*/depths``, ``affordance_2d``, ``tactile``, ``privileged``,
    camera matrices, and unused cameras) that XPolicyLab's recursive ``load_xspark_v1`` would otherwise load and
    discard — and prevents double-decompressing depth streams when depth export is active.
    """
    import h5py

    if decode_images and decode_fn is None:
        from XPolicyLab.utils.process_data import decode_image_bit

        decode_fn = decode_image_bit

    data = {}
    with h5py.File(hdf5_path, "r") as f:
        for instr_key in ("instruction", "instructions"):
            if instr_key in f and isinstance(f[instr_key], h5py.Dataset):
                data[instr_key] = _decode_h5_text_or_json(f[instr_key][()])
        for grp_name in ("state", "action"):
            if grp_name in f and isinstance(f[grp_name], h5py.Group):
                grp = f[grp_name]
                data[grp_name] = {k: item[()] for k, item in grp.items() if isinstance(item, h5py.Dataset)}
        seen_paths = set()
        for paths in camera_candidates.values():
            for keys in paths:
                h5_key = "/".join(keys)
                if h5_key in seen_paths or h5_key not in f or not isinstance(f[h5_key], h5py.Dataset):
                    continue
                seen_paths.add(h5_key)
                val = f[h5_key][()]
                cur = data
                for part in keys[:-1]:
                    cur = cur.setdefault(part, {})
                cur[keys[-1]] = (
                    decode_fn(val) if (decode_images and keys[-1] == "colors" and isinstance(val, np.ndarray)) else val
                )
    return data


def _probe_raw_image_hw_fast(target_inputs, camera_candidates, decode_fn, default_hw):
    """Read and decode only frame 0 of the first readable camera to detect (H, W) without loading a whole episode."""
    import h5py

    for _, _, _, _, input_files in target_inputs:
        for input_path in input_files:
            with h5py.File(input_path, "r") as f:
                for paths in camera_candidates.values():
                    for keys in paths:
                        h5_key = "/".join(keys)
                        if h5_key not in f or not isinstance(f[h5_key], h5py.Dataset):
                            continue
                        ds = f[h5_key]
                        if len(ds) == 0:
                            continue
                        frame0 = np.asarray(decode_fn(ds[0]))
                        if frame0.ndim == 3:
                            return int(frame0.shape[0]), int(frame0.shape[1])
                        if frame0.ndim == 4 and frame0.shape[0] > 0:
                            return int(frame0.shape[1]), int(frame0.shape[2])
    return default_hw


def patch_converter(converter, cameras=None, state_keys=None, action_keys=None, depth_cameras=None):
    """Adapt XPolicyLab's converter for dynamic cameras, 16-bit depth, selective HDF5 loading, and body keys."""
    cam_map = camera_map(cameras)
    converter.CAMERA_CANDIDATES = {key: [("vision", raw_cam, "colors")] for key, raw_cam in cam_map.items()}

    # Patch XPolicyLab's recursive full-file loader with selective HDF5 loading to skip unused/heavy streams.
    orig_load = getattr(converter, "load", None)
    if orig_load is not None and getattr(orig_load, "__module__", "") == "XPolicyLab.utils.data_loader":
        decode_fn = getattr(converter, "decode_image_bit", None)

        def _selective_load(data_path, data_type="xspark", data_version="v1.0"):
            if data_type in {"xspark", "RoboDojo"} and data_version == "v1.0":
                return load_hdf5_selective(
                    data_path,
                    camera_candidates=converter.CAMERA_CANDIDATES,
                    decode_images=True,
                    decode_fn=decode_fn,
                )
            return orig_load(data_path, data_type=data_type, data_version=data_version)

        converter.load = _selective_load

    orig_probe = getattr(converter, "_probe_raw_image_hw", None)
    if orig_probe is not None and getattr(orig_probe, "__module__", "").startswith("transform_lerobot"):
        decode_fn = getattr(converter, "decode_image_bit", None)
        if decode_fn is not None:

            def _fast_probe(target_inputs, data_type, data_version):
                if data_type in {"xspark", "RoboDojo"} and data_version == "v1.0":
                    return _probe_raw_image_hw_fast(
                        target_inputs,
                        converter.CAMERA_CANDIDATES,
                        decode_fn,
                        (converter.DEFAULT_IMAGE_HEIGHT, converter.DEFAULT_IMAGE_WIDTH),
                    )
                return orig_probe(target_inputs, data_type, data_version)

            converter._probe_raw_image_hw = _fast_probe

    if state_keys:
        ordered_state_keys = list(state_keys)
        ordered_action_keys = list(action_keys or state_keys)
        extra_keys = [k for k in ordered_state_keys if k not in STANDARD_STATE_KEYS]
        action_extra_keys = [k for k in ordered_action_keys if k not in STANDARD_STATE_KEYS]
        need_state_patch = bool(extra_keys or action_extra_keys or ordered_state_keys != ordered_action_keys)
        if need_state_patch:
            unknown = [k for k in (*extra_keys, *action_extra_keys) if k not in BODY_STATE_DIMS]
            if unknown:
                raise ValueError(f"Unsupported extra state/action keys for LeRobot export: {unknown}")
            asymmetric = ordered_action_keys != ordered_state_keys
            # Newer XPolicyLab converters natively handle 3D wholebody (waist_joint_state + lift_joint_state) via
            # `body_dim=3`. Do not overwrite their hooks when native support matches.
            native_body_dim = "body_dim" in inspect.signature(converter._extract_qpos).parameters
            if not (not asymmetric and native_body_dim and tuple(ordered_state_keys) == NATIVE_WHOLEBODY_STATE_KEYS):

                def _extract(group, keys):
                    def _fn(data, body_dim=0):
                        parts = [(f"{k}s", converter._get_nested(data, group, f"{k}s")) for k in keys]
                        arr = converter._concat_state_parts(parts, group)
                        if arr is not None:
                            return arr
                        raise ValueError(f"Cannot find {group} data")

                    return _fn

                orig_dims = converter._dims_from_robot_action_info
                extra_dims = [BODY_STATE_DIMS[k] for k in extra_keys]
                extra_motor_names = [name for k in extra_keys for name in BODY_MOTOR_NAMES[k]]
                action_extra_dims = [BODY_STATE_DIMS[k] for k in action_extra_keys]
                action_extra_motor_names = [name for k in action_extra_keys for name in BODY_MOTOR_NAMES[k]]

                def _dims_with_body(robot_action_dim_info):
                    return orig_dims(robot_action_dim_info) + list(extra_dims)

                orig_motors = converter._build_motor_names_from_dims

                def _motors_with_body(per_arm_dims, body_dim=0):
                    arm_count = len(per_arm_dims) - len(extra_dims)
                    if arm_count <= 0:
                        return orig_motors(per_arm_dims)
                    motors = orig_motors(per_arm_dims[:arm_count])
                    motors.extend(extra_motor_names)
                    return motors

                converter._extract_qpos = _extract("state", ordered_state_keys)
                converter._extract_action = _extract("action", ordered_action_keys)
                converter._dims_from_robot_action_info = _dims_with_body
                converter._build_motor_names_from_dims = _motors_with_body

                if asymmetric:
                    state_extra_total = sum(extra_dims)
                    action_extra_total = sum(action_extra_dims)

                    def _create_empty_dataset_asym(
                        repo_id,
                        robot_type,
                        motors,
                        fps,
                        mode="video",
                        *,
                        image_height=converter.DEFAULT_IMAGE_HEIGHT,
                        image_width=converter.DEFAULT_IMAGE_WIDTH,
                        dataset_config=None,
                    ):
                        if dataset_config is None:
                            dataset_config = converter.DEFAULT_DATASET_CONFIG
                        base_motors = (
                            motors[: len(motors) - len(extra_motor_names)] if extra_motor_names else list(motors)
                        )
                        action_motors = list(base_motors) + list(action_extra_motor_names)
                        features = {
                            "observation.state": {"dtype": "float32", "shape": (len(motors),), "names": [list(motors)]},
                            "action": {"dtype": "float32", "shape": (len(action_motors),), "names": [action_motors]},
                        }
                        for cam in converter.CAMERA_CANDIDATES:
                            features[f"observation.images.{cam}"] = {
                                "dtype": mode,
                                "shape": (3, image_height, image_width),
                                "names": ["channels", "height", "width"],
                            }
                        dataset_root = Path(converter.HF_LEROBOT_HOME) / repo_id
                        if dataset_root.exists():
                            shutil.rmtree(dataset_root)
                        return converter.LeRobotDataset.create(
                            repo_id=repo_id,
                            fps=fps,
                            robot_type=robot_type,
                            features=features,
                            use_videos=dataset_config.use_videos,
                            tolerance_s=dataset_config.tolerance_s,
                            image_writer_processes=dataset_config.image_writer_processes,
                            image_writer_threads=dataset_config.image_writer_threads,
                            streaming_encoding=dataset_config.streaming_encoding,
                            video_backend=dataset_config.video_backend,
                            vcodec=dataset_config.vcodec,
                        )

                    def _convert_one_asym(
                        input_path,
                        dataset,
                        data_type,
                        data_version,
                        current_dims,
                        target_dims,
                        image_height,
                        image_width,
                        body_dim=0,
                    ):
                        data = converter.load(str(input_path), data_type=data_type, data_version=data_version)
                        state = np.asarray(converter._extract_qpos(data), dtype=np.float32)
                        action = np.asarray(converter._extract_action(data), dtype=np.float32)
                        if state.ndim != 2 or action.ndim != 2 or state.shape[0] != action.shape[0]:
                            raise ValueError(f"state/action frame mismatch: {state.shape} vs {action.shape}")
                        expected_state_dim = sum(target_dims)
                        arm_total = expected_state_dim - state_extra_total
                        expected_action_dim = arm_total + action_extra_total
                        if state.shape[1] != expected_state_dim:
                            raise ValueError(f"state dim {state.shape[1]} != expected {expected_state_dim}")
                        if action.shape[1] != expected_action_dim:
                            raise ValueError(f"action dim {action.shape[1]} != expected {expected_action_dim}")
                        instruction = converter._choose_instruction(data)
                        if not instruction:
                            raise ValueError("No instruction found")
                        images = {}
                        for camera_name in converter.CAMERA_CANDIDATES:
                            image_array = converter._find_camera_array(data, camera_name, image_height, image_width)
                            if image_array is not None:
                                images[camera_name] = image_array
                        num_frames = state.shape[0]
                        for camera_name in converter.CAMERA_CANDIDATES:
                            image_array = images.get(camera_name)
                            if image_array is None:
                                images[camera_name] = np.zeros(
                                    (num_frames, image_height, image_width, 3), dtype=np.uint8
                                )
                            elif len(image_array) < num_frames:
                                raise ValueError(
                                    f"Camera '{camera_name}' has {len(image_array)} frames but the state sequence has "
                                    f"{num_frames}"
                                )
                        for index in range(num_frames):
                            frame = {
                                "observation.state": state[index],
                                "action": action[index],
                                "task": instruction,
                            }
                            for image_name, image_array in images.items():
                                frame[f"observation.images.{image_name}"] = image_array[index]
                            dataset.add_frame(frame)
                        dataset.save_episode()

                    converter.create_empty_dataset = _create_empty_dataset_asym
                    converter.convert_one = _convert_one_asym

    if depth_cameras:
        depth_map = camera_map(depth_cameras)
        orig_create_empty = converter.create_empty_dataset
        orig_convert_one = converter.convert_one

        def _create_empty_with_depth(*args, **kwargs):
            sig = inspect.signature(orig_create_empty)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            img_h = int(bound.arguments.get("image_height", converter.DEFAULT_IMAGE_HEIGHT))
            img_w = int(bound.arguments.get("image_width", converter.DEFAULT_IMAGE_WIDTH))
            lr_cls = converter.LeRobotDataset
            orig_lr_create = lr_cls.create

            def _lr_create_with_depth(*c_args, **c_kwargs):
                features = dict(c_kwargs.get("features") or {})
                for lr_cam in depth_map:
                    features[f"{DEPTH_FEATURE_PREFIX}{lr_cam}"] = {
                        "dtype": "image",
                        "shape": (1, img_h, img_w),
                        "names": ["channels", "height", "width"],
                    }
                c_kwargs["features"] = features
                return orig_lr_create(*c_args, **c_kwargs)

            lr_cls.create = _lr_create_with_depth
            try:
                return orig_create_empty(*args, **kwargs)
            finally:
                lr_cls.create = orig_lr_create

        def _convert_one_with_depth(
            input_path,
            dataset,
            data_type,
            data_version,
            current_dims,
            target_dims,
            image_height,
            image_width,
            *extra_args,
            **extra_kwargs,
        ):
            import h5py

            depth_streams = {}
            with h5py.File(input_path, "r") as f:
                for lr_cam, raw_cam in depth_map.items():
                    h5_key = f"vision/{raw_cam}/depths"
                    if h5_key not in f:
                        raise ValueError(f"{input_path}: missing required depth stream {h5_key}")
                    ds = f[h5_key]
                    depth_streams[lr_cam] = depth_video.read_hdf5_depth_uint16(
                        ds,
                        target_hw=(int(image_height), int(image_width)),
                    )
            had_instance_add_frame = "add_frame" in getattr(dataset, "__dict__", {})
            orig_add_frame = dataset.add_frame
            frame_idx = 0

            def _add_frame_with_depth(frame, *f_args, **f_kwargs):
                nonlocal frame_idx
                enriched = dict(frame)
                for lr_cam, arr in depth_streams.items():
                    if frame_idx >= len(arr):
                        raise ValueError(
                            f"{input_path}: depth stream for {lr_cam} has {len(arr)} frames, "
                            f"shorter than episode frame {frame_idx}"
                        )
                    enriched[f"{DEPTH_FEATURE_PREFIX}{lr_cam}"] = depth_uint16_to_pil(arr[frame_idx])
                frame_idx += 1
                return orig_add_frame(enriched, *f_args, **f_kwargs)

            dataset.add_frame = _add_frame_with_depth
            try:
                return orig_convert_one(
                    input_path,
                    dataset,
                    data_type,
                    data_version,
                    current_dims,
                    target_dims,
                    image_height,
                    image_width,
                    *extra_args,
                    **extra_kwargs,
                )
            finally:
                if had_instance_add_frame:
                    dataset.add_frame = orig_add_frame
                else:
                    dataset.__dict__.pop("add_frame", None)

        converter.create_empty_dataset = _create_empty_with_depth
        converter.convert_one = _convert_one_with_depth

    orig_finalize = getattr(converter, "finalize_dataset", None)
    if callable(orig_finalize):

        def _finalize_with_data_writer(dataset):
            orig_finalize(dataset)
            if hasattr(dataset, "finalize"):
                dataset.finalize()
            elif hasattr(dataset, "_close_writer"):
                dataset._close_writer()

        converter.finalize_dataset = _finalize_with_data_writer


def _arm_ee_dims_from_quality(quality):
    """Resolve (left_dim, right_dim) = (arm+ee, arm+ee) from sidecar metadata or _robot_info.json."""
    state_dims = quality.get("state_dims") or {}
    if all(k in state_dims for k in STANDARD_STATE_KEYS):
        return (
            int(state_dims["left_arm_joint_state"]) + int(state_dims["left_ee_joint_state"]),
            int(state_dims["right_arm_joint_state"]) + int(state_dims["right_ee_joint_state"]),
        )
    joint_names = quality.get("joint_names") or {}
    hand_names = quality.get("hand_joint_names") or {}
    if hand_names:
        l_arm = len(joint_names.get("left_arm_joint_state") or ()) or 7
        r_arm = len(joint_names.get("right_arm_joint_state") or ()) or 7
        l_ee = len(hand_names.get("left_ee_joint_state") or ()) or len(next(iter(hand_names.values())))
        r_ee = len(hand_names.get("right_ee_joint_state") or ()) or l_ee
        return l_arm + l_ee, r_arm + r_ee
    robot_model = quality.get("robot_model")
    if robot_model:
        robot_info_path = ROOT / "env_cfg/robot/_robot_info.json"
        if robot_info_path.is_file():
            robot_info = json.loads(robot_info_path.read_text()).get(robot_model)
            if robot_info:
                arm_dims = robot_info.get("arm_dim", [7, 7])
                ee_dims = robot_info.get("ee_dim", [1, 1])
                return int(arm_dims[0]) + int(ee_dims[0]), int(arm_dims[1]) + int(ee_dims[1])
    return 8, 8


def _motor_names_for_keys(quality, keys):
    extra_keys = [k for k in keys if k not in STANDARD_STATE_KEYS]
    unknown = [k for k in extra_keys if k not in BODY_STATE_DIMS]
    if unknown:
        raise ValueError(f"Unsupported extra state/action keys for LeRobot export: {unknown}")
    left_dim, right_dim = _arm_ee_dims_from_quality(quality)
    motors = [f"left_joint_{i}" for i in range(left_dim)] + [f"right_joint_{i}" for i in range(right_dim)]
    for k in extra_keys:
        motors.extend(BODY_MOTOR_NAMES[k])
    return motors


def state_motor_names(quality):
    """Return ordered LeRobot v3 motor names for `observation.state` from a quality sidecar."""
    return _motor_names_for_keys(quality, list(quality.get("state_keys") or STANDARD_STATE_KEYS))


def action_motor_names(quality):
    """Return ordered LeRobot v3 motor names for `action` from a quality sidecar."""
    return _motor_names_for_keys(quality, action_keys_of(quality))


def lerobot_feature_schema(quality, image_hw=(480, 640), mode="video", include_tactile=False, include_depth=True):
    """Build LeRobot v3 feature schema for Dex1-1, fixed/mobile Sharpa Wave, depth, and tactile streams.

    Depth maps are declared as lossless 16-bit FFV1 (`gray16le` `.mkv`, `uint16` mm) videos under
    `observation.depth.<cam>`. PhysX elastomer forces (N) and official_tacmap_depth (m / vendor_uint8) are always
    declared as independent features and never converted or conflated.
    """
    state_motors = state_motor_names(quality)
    action_motors = action_motor_names(quality)
    h, w = int(image_hw[0]), int(image_hw[1])
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(state_motors),), "names": [state_motors]},
        "action": {"dtype": "float32", "shape": (len(action_motors),), "names": [action_motors]},
    }
    for cam in camera_map(quality.get("cameras")):
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (3, h, w),
            "names": ["channels", "height", "width"],
        }
    depth_meta = quality.get("depth") if include_depth else None
    if depth_meta and depth_meta.get("cameras"):
        fps = quality.get("fps", 30)
        for cam in camera_map(depth_meta["cameras"]):
            features[f"{DEPTH_FEATURE_PREFIX}{cam}"] = depth_video.build_depth_video_feature(h, w, fps=fps)
    tactile = quality.get("tactile") if include_tactile else None
    if tactile:
        if "physx_elastomer_force" in tactile:
            pf = tactile["physx_elastomer_force"]
            links = list(pf["link_names"])
            features["observation.tactile.physx_elastomer_force_n"] = {
                "dtype": "float32",
                "shape": (len(links), 3),
                "names": [links, ["fx_N", "fy_N", "fz_N"]],
            }
            features["observation.tactile.physx_elastomer_force_norm_n"] = {
                "dtype": "float32",
                "shape": (len(links),),
                "names": [links],
            }
        if "official_tacmap_depth" in tactile:
            tm = tactile["official_tacmap_depth"]
            links = list(tm["link_names"])
            th, tw = int(tm["shape_hw"][0]), int(tm["shape_hw"][1])
            units = tm.get("units") or {}
            if "depth_m" in units:
                features["observation.tactile.official_tacmap_depth_m"] = {
                    "dtype": "float32",
                    "shape": (len(links), th, tw),
                    "names": [links, "height", "width"],
                }
            if "depth_uint8" in units:
                features["observation.tactile.official_tacmap_depth_uint8"] = {
                    "dtype": "uint8",
                    "shape": (len(links), th, tw),
                    "names": [links, "height", "width"],
                }
    return features


def valid_jpeg(buf):
    """True when an HDF5 NUL-padded byte buffer holds a complete SOI..EOI JPEG stream."""
    if isinstance(buf, bytes | bytearray | np.bytes_) and len(buf) >= 4:
        if buf[:2] == b"\xff\xd8" and buf[-2:] == b"\xff\xd9":
            return True
    trimmed = bytes(buf).rstrip(b"\x00")
    return len(trimmed) >= 4 and trimmed.startswith(b"\xff\xd8") and trimmed.endswith(b"\xff\xd9")


def max_block_diff(decoded_rgb, raw_rgb, block=BLOCK_SIZE):
    """Largest mean absolute pixel difference (0-255) over `block` x `block` tiles between two HxWxC RGB frames."""
    a = np.asarray(decoded_rgb, dtype=np.float32)
    b = np.asarray(raw_rgb, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Frame shape mismatch: {a.shape} vs {b.shape}")
    h, w, c = a.shape
    hb, wb = h // block, w // block
    if hb == 0 or wb == 0:
        return float(np.abs(a - b).mean())
    cropped = np.abs(a[: hb * block, : wb * block] - b[: hb * block, : wb * block])
    return float(cropped.reshape(hb, block, wb, block, c).mean(axis=(1, 3, 4)).max())


def _check_depth_hdf5(h5file, path, quality):
    """Validate optional per-camera metric depth (and camera matrix) datasets under `vision/<camera>/`."""
    depth_meta = quality.get("depth")
    if not depth_meta:
        return
    n = int(quality["frames"])
    cams = list(depth_meta.get("cameras") or ())
    if not cams:
        raise ValueError(f"{path}: depth metadata declares no cameras")
    shapes = depth_meta.get("shapes") or {}
    for cam in cams:
        key = f"vision/{cam}/depths"
        if key not in h5file:
            raise ValueError(f"{path}: missing depth dataset {key}")
        ds = h5file[key]
        expected_hw = tuple(int(x) for x in shapes[cam]) if cam in shapes else None
        dmeta = depth_video.inspect_hdf5_depth_dataset(ds, path=path, key=key)
        if dmeta["frames"] < n or (expected_hw is not None and dmeta["shape_hw"] != expected_hw):
            raise ValueError(
                f"{path} {key}: frames={dmeta['frames']} hw={dmeta['shape_hw']}, expected (>={n}, {expected_hw})"
            )
    for cam in depth_meta.get("has_intrinsics") or ():
        k_key = f"vision/{cam}/intrinsic_matrix"
        if k_key not in h5file or tuple(h5file[k_key].shape) != (3, 3):
            raise ValueError(f"{path}: missing or malformed {k_key}")
    for cam in depth_meta.get("has_extrinsics") or ():
        ext_key = f"vision/{cam}/extrinsic_matrices"
        if ext_key not in h5file or len(h5file[ext_key]) < n or tuple(h5file[ext_key].shape[1:]) != (4, 4):
            raise ValueError(f"{path}: missing or malformed {ext_key}")


def _check_affordance_2d_hdf5(h5file, path, quality):
    """Validate optional per-frame 2D affordance HDF5 datasets under `affordance_2d/<camera>/`."""
    aff2d = quality.get("affordance_2d")
    if not aff2d:
        return
    n = int(quality["frames"])
    cams = list(aff2d.get("cameras") or ())
    if not cams:
        raise ValueError(f"{path}: affordance_2d metadata declares no cameras")
    hm_h, hm_w = int(aff2d["heatmap_hw"][0]), int(aff2d["heatmap_hw"][1])
    top_k = int(aff2d["top_k"])
    for cam in cams:
        grp_key = f"affordance_2d/{cam}"
        if grp_key not in h5file:
            raise ValueError(f"{path}: missing affordance_2d group {grp_key}")
        grp = h5file[grp_key]
        for sub, expected_tail in (
            ("object_bbox_xyxy_norm", (4,)),
            ("affordance_bbox_xyxy_norm", (4,)),
            ("keypoints_xy_score", (top_k, 3)),
            ("selected_grasp_xy_norm", (2,)),
            ("heatmap_uint8", (hm_h, hm_w)),
        ):
            if sub not in grp:
                raise ValueError(f"{path}: missing dataset {grp_key}/{sub}")
            ds = grp[sub]
            if len(ds) < n or tuple(ds.shape[1:]) != expected_tail:
                raise ValueError(f"{path} {grp_key}/{sub}: shape {ds.shape}, expected (>={n}, *{expected_tail})")
            arr = ds[:n]
            if sub == "heatmap_uint8":
                if arr.dtype != np.uint8:
                    raise ValueError(f"{path} {grp_key}/{sub}: expected uint8 dtype, got {arr.dtype}")
                continue
            if not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(f"{path} {grp_key}/{sub}: expected floating dtype, got {arr.dtype}")
            if np.isinf(arr).any():
                raise ValueError(f"{path} {grp_key}/{sub}: contains Inf")
            fin = np.isfinite(arr)
            all_fin = fin.all(axis=-1)
            any_fin = fin.any(axis=-1)
            if np.any(any_fin & ~all_fin):
                raise ValueError(f"{path} {grp_key}/{sub}: partially NaN row")
            if sub in ("object_bbox_xyxy_norm", "affordance_bbox_xyxy_norm"):
                if np.any(all_fin):
                    v_arr = arr[all_fin]
                    if np.any(v_arr < -1e-5) or np.any(v_arr > 1.0 + 1e-5):
                        raise ValueError(f"{path} {grp_key}/{sub}: normalized bbox outside [0, 1]")
                    if np.any(v_arr[:, 2] < v_arr[:, 0] - 1e-5) or np.any(v_arr[:, 3] < v_arr[:, 1] - 1e-5):
                        raise ValueError(f"{path} {grp_key}/{sub}: invalid bbox ordering (x2 < x1 or y2 < y1)")
            elif sub == "keypoints_xy_score":
                if np.any(all_fin):
                    v_arr = arr[all_fin]
                    coords = v_arr[:, :2]
                    if np.any(coords < -1e-5) or np.any(coords > 1.0 + 1e-5):
                        raise ValueError(f"{path} {grp_key}/{sub}: normalized keypoint coords outside [0, 1]")
                    if np.any(v_arr[:, 2] < -1e-5):
                        raise ValueError(f"{path} {grp_key}/{sub}: negative keypoint score")
            elif sub == "selected_grasp_xy_norm":
                if np.any(all_fin):
                    v_arr = arr[all_fin]
                    if np.any(v_arr < -1e-5) or np.any(v_arr > 1.0 + 1e-5):
                        raise ValueError(f"{path} {grp_key}/{sub}: normalized selected grasp coords outside [0, 1]")


def export_affordance_2d_jsonl(
    chosen,
    output_dir,
    *,
    cameras=None,
    frame_stride=1,
    save_heatmaps=True,
    save_overlays=False,
):
    """Export 2D affordance annotations from selected raw HDF5 episodes to VLM/VLA JSONL + heatmap PNGs."""
    from scripts.objects.affordance_2d import export_hdf5_to_vlm_jsonl

    return export_hdf5_to_vlm_jsonl(
        [path for path, _ in chosen],
        Path(output_dir),
        cameras=cameras,
        frame_stride=frame_stride,
        save_heatmaps=save_heatmaps,
        save_overlays=save_overlays,
    )


def _check_tactile_hdf5(h5file, path, quality):
    """Validate optional independent tactile HDF5 streams without conflating PhysX forces (N) and tacmap depth."""
    tactile = quality.get("tactile")
    if not tactile:
        return
    n = quality["frames"]
    if "physx_elastomer_force" in tactile:
        pf = tactile["physx_elastomer_force"]
        channels = int(pf["channels"])
        expected_links = list(pf.get("link_names") or ())
        if TACTILE_PHYSX_GROUP not in h5file:
            raise ValueError(f"{path}: missing tactile group {TACTILE_PHYSX_GROUP}")
        forbidden = _PHYSX_FORBIDDEN_DEPTH_KEYS & set(h5file[TACTILE_PHYSX_GROUP].keys())
        if forbidden:
            raise ValueError(f"{path} {TACTILE_PHYSX_GROUP}: contains forbidden depth datasets {sorted(forbidden)}")
        for suffix, expected_shape in (("force_world_n", (channels, 3)), ("force_norm_n", (channels,))):
            key = f"{TACTILE_PHYSX_GROUP}/{suffix}"
            if key not in h5file:
                raise ValueError(f"{path}: missing tactile dataset {key}")
            ds = h5file[key]
            if len(ds) < n or tuple(ds.shape[1:]) != expected_shape:
                raise ValueError(f"{path} {key}: shape {ds.shape}, expected (>={n}, *{expected_shape})")
            unit = ds.attrs.get("unit")
            if unit != "N":
                raise ValueError(f"{path} {key}: expected unit 'N', got {unit!r}")
            if expected_links and json.loads(ds.attrs.get("link_names", "[]")) != expected_links:
                raise ValueError(f"{path} {key}: link_names attr does not match sidecar metadata")
            arr = ds[:n]
            if not np.isfinite(arr).all():
                raise ValueError(f"{path} {key}: non-finite PhysX elastomer force")
            if suffix == "force_norm_n" and np.any(arr < 0.0):
                raise ValueError(f"{path} {key}: force_norm_n must be >= 0 (N)")
    if "official_tacmap_depth" in tactile:
        tm = tactile["official_tacmap_depth"]
        channels = int(tm["channels"])
        th, tw = int(tm["shape_hw"][0]), int(tm["shape_hw"][1])
        expected_links = list(tm.get("link_names") or ())
        units = tm.get("units") or {}
        if not units:
            raise ValueError(f"{path}: official_tacmap_depth declares no depth datasets")
        if TACTILE_TACMAP_GROUP not in h5file:
            raise ValueError(f"{path}: missing tactile group {TACTILE_TACMAP_GROUP}")
        forbidden = _TACMAP_FORBIDDEN_FORCE_KEYS & set(h5file[TACTILE_TACMAP_GROUP].keys())
        if forbidden:
            raise ValueError(f"{path} {TACTILE_TACMAP_GROUP}: contains forbidden force datasets {sorted(forbidden)}")
        for sub, expected_unit in units.items():
            key = f"{TACTILE_TACMAP_GROUP}/{sub}"
            if key not in h5file:
                raise ValueError(f"{path}: missing tactile dataset {key}")
            ds = h5file[key]
            if len(ds) < n or tuple(ds.shape[1:]) != (channels, th, tw):
                raise ValueError(f"{path} {key}: shape {ds.shape}, expected (>={n}, {channels}, {th}, {tw})")
            unit = ds.attrs.get("unit")
            if unit != expected_unit or unit == "N":
                raise ValueError(f"{path} {key}: invalid depth unit {unit!r} (expected {expected_unit!r}, never 'N')")
            if ds.attrs.get("mode") != "official_tacmap_depth":
                raise ValueError(f"{path} {key}: expected mode 'official_tacmap_depth'")
            if not bool(ds.attrs.get("force_conversion_prohibited", False)):
                raise ValueError(f"{path} {key}: force_conversion_prohibited attr must be True")
            if expected_links and json.loads(ds.attrs.get("link_names", "[]")) != expected_links:
                raise ValueError(f"{path} {key}: link_names attr does not match sidecar metadata")
            arr = ds[:n]
            if sub == "depth_m":
                if not np.isfinite(arr).all() or np.any(arr < 0.0):
                    raise ValueError(f"{path} {key}: depth_m must be finite and >= 0")
            elif sub == "depth_uint8":
                if arr.dtype != np.uint8:
                    raise ValueError(f"{path} {key}: expected uint8 dtype, got {arr.dtype}")


def _available_cpus():
    """Return available CPU count, honoring Slurm allocation env vars when present."""
    for env_key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        raw = os.environ.get(env_key)
        if raw:
            try:
                val = int(raw.split("(")[0].strip())
                if val > 0:
                    return val
            except ValueError:
                pass
    return max(1, int(os.cpu_count() or 1))


def _resolve_workers(workers, item_count, *, threshold=8, max_auto=16):
    """Resolve worker process count for parallel check/verify loops."""
    if item_count <= 1:
        return 1
    if workers is not None:
        return max(1, min(int(workers), item_count))
    if item_count < threshold:
        return 1
    return max(1, min(max_auto, _available_cpus(), item_count))


def _check_one_raw_episode(item):
    """Validate one `(path, quality)` raw HDF5 episode (top-level picklable for ProcessPoolExecutor)."""
    import h5py

    path, quality = item
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw trajectory HDF5: {path}")
    n = int(quality["frames"])
    with h5py.File(path, "r") as f:
        for camera in quality.get("cameras") or CAMERAS.values():
            stream = f[f"vision/{camera}/colors"]
            if len(stream) < n:
                raise ValueError(f"{path} {camera}: {len(stream)} frames, expected {n}")
            for frame_idx, buf in enumerate(stream[:n]):
                if not valid_jpeg(buf):
                    raise ValueError(f"{path} {camera} frame {frame_idx}: truncated or corrupt JPEG")
        _check_depth_hdf5(f, path, quality)
        _check_affordance_2d_hdf5(f, path, quality)
        _check_tactile_hdf5(f, path, quality)


def _is_obs_path(path):
    """True when `path` (or its symlink target) lives under an object-store FUSE mount."""
    prefix = os.environ.get("OFW_OBJECT_STORE_PREFIX", "/mnt/object_store/")
    if not prefix:
        return False
    p = Path(path)
    if str(p).startswith(prefix):
        return True
    try:
        return str(p.resolve()).startswith(prefix)
    except OSError:
        return False


def check_raw_episodes(chosen, *, require_depth=False, workers=None):
    """Fail before multi-hour conversion if any chosen HDF5 is missing, has corrupt JPEGs, or invalid side streams."""
    depth_cameras_from_chosen(chosen, require_depth=require_depth)
    max_auto = 8 if any(_is_obs_path(p) for p, _ in chosen) else 16
    num_workers = _resolve_workers(workers, len(chosen), threshold=_CHECK_RAW_PARALLEL_THRESHOLD, max_auto=max_auto)
    if num_workers <= 1:
        for item in chosen:
            _check_one_raw_episode(item)
        return
    spawn = multiprocessing.get_context("spawn")
    chunksize = max(1, len(chosen) // (num_workers * 4))
    with ProcessPoolExecutor(num_workers, mp_context=spawn) as pool:
        # Consume in order so the first failing episode in `chosen` raises deterministically.
        for _ in pool.map(_check_one_raw_episode, chosen, chunksize=chunksize):
            pass


def compute_av1_threads(workers, cameras, cpus=None):
    """Compute per-encoder SVT-AV1 logical-processor limit (`lp`) to avoid CPU oversubscription across shards."""
    total_cpus = max(1, int(cpus)) if cpus is not None else _available_cpus()
    num_cams = max(1, int(cameras)) if isinstance(cameras, int) else max(1, len(camera_map(cameras)))
    active_encoders = max(1, int(workers)) * num_cams
    return max(1, min(MAX_AUTO_AV1_THREADS, total_cpus // active_encoders))


def compute_image_writer_budget(workers, has_depth, cpus=None):
    """Return `(image_writer_processes, image_writer_threads)` scaled to CPU budget without child-process bloat.

    Video-only datasets need no image writer workers. Depth datasets use Pillow's GIL-releasing C PNG encoder in
    threads (`image_writer_processes=0`) so all shards share the `compress_level=1` patch without spawning extra
    worker processes per shard.
    """
    if not has_depth:
        return 0, 0
    total_cpus = max(1, int(cpus)) if cpus is not None else _available_cpus()
    eff_workers = max(1, int(workers))
    per_worker = max(2, total_cpus // eff_workers)
    threads = min(16 if eff_workers == 1 else 8, per_worker)
    return 0, threads


def _merge_svtav1_params(existing, *, lp=None):
    """Insert or replace `lp=<N>` in a colon-separated FFmpeg `svtav1-params` string."""
    parts = [p for p in str(existing or "").split(":") if p]
    if lp is not None:
        lp_int = int(lp)
        if lp_int < 1:
            raise ValueError(f"SVT-AV1 thread count lp must be >= 1, got {lp!r}")
        parts = [p for p in parts if not p.startswith("lp=")]
        parts.append(f"lp={lp_int}")
    return ":".join(parts)


def _normalize_av1_nvenc_options(options, *, preset=DEFAULT_NVENC_PRESET):
    """Translate LeRobot/SVT-AV1 encoder options into FFmpeg `av1_nvenc` constqp options."""
    opts = dict(options or {})
    crf = opts.pop("crf", None)
    opts.pop("svtav1-params", None)
    if crf is not None and "qp" not in opts and "cq" not in opts:
        opts["rc"] = "constqp"
        opts["qp"] = str(crf)
    cur_preset = str(opts.get("preset") or "")
    if not cur_preset.startswith("p"):
        opts["preset"] = str(preset or DEFAULT_NVENC_PRESET)
    return opts


def _transform_stream_options(codec_name, options, *, av1_threads=None, nvenc_preset=DEFAULT_NVENC_PRESET):
    opts = dict(options or {})
    if codec_name == "libsvtav1" and av1_threads:
        opts["svtav1-params"] = _merge_svtav1_params(opts.get("svtav1-params"), lp=av1_threads)
    elif codec_name == "av1_nvenc":
        opts = _normalize_av1_nvenc_options(opts, preset=nvenc_preset)
    return opts


class _WrappedCodecContext:
    """Proxy around a PyAV write stream's ``codec_context`` normalizing ``options`` and ``open()``."""

    def __init__(self, codec_context, *, codec_name, av1_threads=None, nvenc_preset=DEFAULT_NVENC_PRESET):
        object.__setattr__(self, "_cc", codec_context)
        object.__setattr__(self, "_codec_name", codec_name)
        object.__setattr__(self, "_av1_threads", av1_threads)
        object.__setattr__(self, "_nvenc_preset", nvenc_preset)

    def _sync_options(self):
        cc = object.__getattribute__(self, "_cc")
        cur_opts = getattr(cc, "options", None)
        transformed = _transform_stream_options(
            object.__getattribute__(self, "_codec_name"),
            cur_opts,
            av1_threads=object.__getattribute__(self, "_av1_threads"),
            nvenc_preset=object.__getattribute__(self, "_nvenc_preset"),
        )
        if cur_opts != transformed:
            cc.options = transformed

    def open(self, *args, **kwargs):
        self._sync_options()
        return object.__getattribute__(self, "_cc").open(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_cc"), name)

    def __setattr__(self, name, value):
        cc = object.__getattribute__(self, "_cc")
        if name == "options":
            value = _transform_stream_options(
                object.__getattribute__(self, "_codec_name"),
                value,
                av1_threads=object.__getattribute__(self, "_av1_threads"),
                nvenc_preset=object.__getattribute__(self, "_nvenc_preset"),
            )
        setattr(cc, name, value)


class _WrappedVideoStream:
    """Thin proxy around a PyAV write stream enforcing SVT-AV1 / av1_nvenc options via ``stream.options``,
    ``stream.codec_context.options``, or in-place option dict mutation before first ``encode()``."""

    def __init__(self, stream, *, codec_name, av1_threads=None, nvenc_preset=DEFAULT_NVENC_PRESET):
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_codec_name", codec_name)
        object.__setattr__(self, "_av1_threads", av1_threads)
        object.__setattr__(self, "_nvenc_preset", nvenc_preset)
        object.__setattr__(self, "_encoded_started", False)

    def _sync_options_before_encode(self):
        stream = object.__getattribute__(self, "_stream")
        codec_name = object.__getattribute__(self, "_codec_name")
        av1_threads = object.__getattribute__(self, "_av1_threads")
        nvenc_preset = object.__getattribute__(self, "_nvenc_preset")
        cc = getattr(stream, "codec_context", None)
        if cc is not None and hasattr(cc, "options"):
            cur_cc_opts = cc.options
            new_cc_opts = _transform_stream_options(
                codec_name, cur_cc_opts, av1_threads=av1_threads, nvenc_preset=nvenc_preset
            )
            if cur_cc_opts != new_cc_opts:
                cc.options = new_cc_opts
        if hasattr(stream, "options"):
            cur_opts = stream.options
            new_opts = _transform_stream_options(
                codec_name, cur_opts, av1_threads=av1_threads, nvenc_preset=nvenc_preset
            )
            if cur_opts != new_opts:
                stream.options = new_opts

    def encode(self, *args, **kwargs):
        if not object.__getattribute__(self, "_encoded_started"):
            self._sync_options_before_encode()
            object.__setattr__(self, "_encoded_started", True)
        return object.__getattribute__(self, "_stream").encode(*args, **kwargs)

    def __getattr__(self, name):
        stream = object.__getattribute__(self, "_stream")
        if name == "codec_context":
            return _WrappedCodecContext(
                stream.codec_context,
                codec_name=object.__getattribute__(self, "_codec_name"),
                av1_threads=object.__getattribute__(self, "_av1_threads"),
                nvenc_preset=object.__getattribute__(self, "_nvenc_preset"),
            )
        return getattr(stream, name)

    def __setattr__(self, name, value):
        stream = object.__getattribute__(self, "_stream")
        if name == "options":
            value = _transform_stream_options(
                object.__getattribute__(self, "_codec_name"),
                value,
                av1_threads=object.__getattribute__(self, "_av1_threads"),
                nvenc_preset=object.__getattribute__(self, "_nvenc_preset"),
            )
        setattr(stream, name, value)


class _WrappedWriteContainer:
    """Proxy around a PyAV OutputContainer (Cython cdef class) to inject SVT-AV1 `lp` or `av1_nvenc` stream options."""

    _VIDEO_CODECS = frozenset({"libsvtav1", "av1_nvenc", "h264_nvenc", "libx264", "libx265", "h264", "hevc"})

    def __init__(self, container, *, av1_threads=None, vcodec=None, nvenc_preset=DEFAULT_NVENC_PRESET):
        self._container = container
        self._av1_threads = av1_threads
        self._vcodec = vcodec
        self._nvenc_preset = nvenc_preset

    def __enter__(self):
        self._container.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._container.__exit__(exc_type, exc_val, exc_tb)

    def add_stream(self, *args, **kwargs):
        if "template" in kwargs and isinstance(kwargs["template"], _WrappedVideoStream):
            kwargs["template"] = object.__getattribute__(kwargs["template"], "_stream")
        if args:
            codec_name = args[0]
            rest_args = args[1:]
            via_kw = False
        elif "codec_name" in kwargs:
            codec_name = kwargs.pop("codec_name")
            rest_args = ()
            via_kw = True
        else:
            return self._container.add_stream(*args, **kwargs)

        if not isinstance(codec_name, str) or codec_name not in self._VIDEO_CODECS:
            if via_kw:
                kwargs["codec_name"] = codec_name
                return self._container.add_stream(**kwargs)
            return self._container.add_stream(codec_name, *rest_args, **kwargs)

        target_codec = self._vcodec or codec_name
        has_opts = "options" in kwargs and kwargs["options"] is not None
        if has_opts or target_codec == "av1_nvenc" or (target_codec == "libsvtav1" and self._av1_threads):
            kwargs["options"] = _transform_stream_options(
                target_codec,
                kwargs.get("options"),
                av1_threads=self._av1_threads,
                nvenc_preset=self._nvenc_preset,
            )
        if via_kw:
            kwargs["codec_name"] = target_codec
            stream = self._container.add_stream(**kwargs)
        else:
            stream = self._container.add_stream(target_codec, *rest_args, **kwargs)
        if target_codec == "libsvtav1" and self._av1_threads:
            cc = getattr(stream, "codec_context", None)
            if cc is not None:
                try:
                    cc.thread_count = int(self._av1_threads)
                except Exception:
                    pass
            try:
                stream.thread_count = int(self._av1_threads)
            except Exception:
                pass
        if target_codec == "av1_nvenc" or (target_codec == "libsvtav1" and self._av1_threads):
            return _WrappedVideoStream(
                stream, codec_name=target_codec, av1_threads=self._av1_threads, nvenc_preset=self._nvenc_preset
            )
        return stream

    def __getattr__(self, name):
        return getattr(self._container, name)


def patch_av_encoder_options(av_module, *, av1_threads=None, vcodec=None, nvenc_preset=DEFAULT_NVENC_PRESET):
    """Wrap ``av.open`` for write-mode containers to apply SVT-AV1 `lp` thread cap and/or `av1_nvenc` translation.

    When neither ``av1_threads`` nor ``vcodec == 'av1_nvenc'`` is active, restores the original ``av.open`` if
    previously patched.
    """
    if not av1_threads and vcodec != "av1_nvenc":
        orig = getattr(av_module, "_ofw_orig_open", None)
        if orig is not None:
            av_module.open = orig
        return
    if getattr(av_module, "_ofw_orig_open", None) is None:
        av_module._ofw_orig_open = av_module.open
    orig_open = av_module._ofw_orig_open

    def _patched_open(file, mode="r", *args, **kwargs):
        container = orig_open(file, mode, *args, **kwargs)
        if isinstance(mode, str) and "w" in mode:
            return _WrappedWriteContainer(
                container,
                av1_threads=av1_threads,
                vcodec=vcodec if vcodec == "av1_nvenc" else None,
                nvenc_preset=nvenc_preset,
            )
        return container

    av_module.open = _patched_open


def _check_vcodec_available(vcodec):
    """Fail fast when a hardware codec (e.g. `av1_nvenc`) is absent from the local PyAV/FFmpeg build."""
    if vcodec not in SUPPORTED_VCODECS:
        raise ValueError(f"Unsupported vcodec {vcodec!r}; expected one of {SUPPORTED_VCODECS}")
    if vcodec == "libsvtav1":
        return
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(f"vcodec={vcodec!r} requires PyAV (`av`) in the export environment") from exc
    try:
        av.codec.Codec(vcodec, "w")
    except Exception as exc:
        raise RuntimeError(
            f"Requested video codec {vcodec!r} is not available in this FFmpeg/PyAV build: {exc}"
        ) from exc
    codec_ctx_cls = getattr(av, "CodecContext", None)
    if codec_ctx_cls is not None and hasattr(codec_ctx_cls, "create"):
        from fractions import Fraction

        ctx = None
        try:
            ctx = codec_ctx_cls.create(vcodec, "w")
            ctx.width = 64
            ctx.height = 64
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, 30)
            ctx.open()
        except Exception as exc:
            raise RuntimeError(
                f"Requested hardware video codec {vcodec!r} failed encoder initialization on this host "
                f"(use --vcodec libsvtav1 for CPU SVT-AV1): {exc}"
            ) from exc
        finally:
            if ctx is not None and hasattr(ctx, "close"):
                try:
                    ctx.close()
                except Exception:
                    pass


DEFAULT_ENCODER_QUEUE_MAXSIZE = 64


class _BlockingPutQueue(queue.Queue):
    """Bounded Queue whose put()/put_nowait() always block instead of timing out and dropping frames."""

    def put(self, item, block=True, timeout=None):
        return super().put(item, block=True, timeout=None)

    def put_nowait(self, item):
        return super().put(item, block=True, timeout=None)


_RESULT_QUEUE_ATTRS = frozenset({"_result_queues", "result_queues", "_result_queue", "result_queue"})
_QUEUE_PATCH_LOCK = threading.Lock()
_QUEUE_PATCH_TLS = threading.local()
_QUEUE_PATCH_DEPTH = 0
_ORIG_QUEUE_CLS = queue.Queue
_ORIG_MODULE_QUEUES: dict[int, tuple[object, object]] = {}


def _wrap_encoder_queues(obj, maxsize: int) -> None:
    """Convert plain frame ``queue.Queue`` attributes on ``obj`` into ``_BlockingPutQueue``.

    Skips result queues (e.g. ``_result_queues``) so ``maxsize=1`` completion queues stay intact.
    """
    if maxsize <= 0:
        return
    try:
        attrs = vars(obj)
    except TypeError:
        return
    for attr_name, val in list(attrs.items()):
        if attr_name in _RESULT_QUEUE_ATTRS:
            continue
        if isinstance(val, queue.Queue) and not isinstance(val, _BlockingPutQueue):
            bq = _BlockingPutQueue(maxsize=maxsize)
            while True:
                try:
                    bq.put(val.get_nowait())
                except queue.Empty:
                    break
            setattr(obj, attr_name, bq)
        elif isinstance(val, dict):
            for k, v in list(val.items()):
                if isinstance(v, queue.Queue) and not isinstance(v, _BlockingPutQueue):
                    bq = _BlockingPutQueue(maxsize=maxsize)
                    while True:
                        try:
                            bq.put(v.get_nowait())
                        except queue.Empty:
                            break
                    val[k] = bq


def _thread_local_queue_factory(maxsize=0):
    target_ms = getattr(_QUEUE_PATCH_TLS, "target_maxsize", None)
    if target_ms is not None and target_ms > 0 and maxsize == target_ms and maxsize != 1:
        return _BlockingPutQueue(maxsize=target_ms)
    return _ORIG_QUEUE_CLS(maxsize=maxsize)


def _call_with_blocking_frame_queues(fn, target_maxsize: int, *args, **kwargs):
    """Run ``fn`` (e.g. ``StreamingVideoEncoder.start_episode``) so newly created frame queues are
    ``_BlockingPutQueue`` *before* worker threads capture them by reference, leaving ``maxsize=1``
    result queues untouched and avoiding post-start queue replacement / thread orphaning."""
    global _QUEUE_PATCH_DEPTH
    fn_globals = getattr(fn, "__globals__", None)
    has_direct_queue_sym = isinstance(fn_globals, dict) and fn_globals.get("Queue") is _ORIG_QUEUE_CLS
    prev_target = getattr(_QUEUE_PATCH_TLS, "target_maxsize", None)
    with _QUEUE_PATCH_LOCK:
        if _QUEUE_PATCH_DEPTH == 0:
            queue.Queue = _thread_local_queue_factory
        _QUEUE_PATCH_DEPTH += 1
        if has_direct_queue_sym:
            gid = id(fn_globals)
            if gid not in _ORIG_MODULE_QUEUES:
                _ORIG_MODULE_QUEUES[gid] = (fn_globals, fn_globals["Queue"])
            fn_globals["Queue"] = _thread_local_queue_factory
    _QUEUE_PATCH_TLS.target_maxsize = target_maxsize
    try:
        return fn(*args, **kwargs)
    finally:
        _QUEUE_PATCH_TLS.target_maxsize = prev_target
        with _QUEUE_PATCH_LOCK:
            if has_direct_queue_sym:
                gid = id(fn_globals)
                saved = _ORIG_MODULE_QUEUES.pop(gid, None)
                if saved is not None:
                    saved[0]["Queue"] = saved[1]
            _QUEUE_PATCH_DEPTH -= 1
            if _QUEUE_PATCH_DEPTH == 0:
                queue.Queue = _ORIG_QUEUE_CLS


_ENCODER_QUEUE_HOOKS = (
    "start_episode",
    "start_encoding",
    "start",
    "open",
    "feed_frame",
    "add_frame",
    "encode_frame",
)


def patch_streaming_encoder(
    cls,
    av1_preset=DEFAULT_AV1_PRESET,
    av1_threads=None,
    vcodec=None,
    queue_maxsize=DEFAULT_ENCODER_QUEUE_MAXSIZE,
):
    """Configure LeRobot's StreamingVideoEncoder for bounded blocking queues, SVT-AV1 preset/threads, or av1_nvenc.

    Replaces LeRobot's timeout-dropping queue with a bounded ``_BlockingPutQueue`` (default ``maxsize=64``) so
    memory stays strictly capped without dropping frames. For ``av1_nvenc``, keeps ``self.vcodec == 'libsvtav1'``
    inside ``StreamingVideoEncoder`` so LeRobot's native AV1 option builder still emits ``g=2`` and ``crf=18``, while
    ``patch_av_encoder_options`` translates the PyAV stream to ``av1_nvenc`` + ``rc=constqp, qp=18, preset=p4``.
    """
    if getattr(cls, "_ofw_orig_init", None) is None:
        cls._ofw_orig_init = cls.__init__
    orig_init = cls._ofw_orig_init
    orig_methods = getattr(cls, "_ofw_orig_methods", None)
    if orig_methods is None:
        orig_methods = {}
        for mname in _ENCODER_QUEUE_HOOKS:
            if mname in cls.__dict__ and callable(cls.__dict__[mname]):
                orig_methods[mname] = cls.__dict__[mname]
        cls._ofw_orig_methods = orig_methods

    eff_maxsize = int(queue_maxsize) if queue_maxsize is not None else DEFAULT_ENCODER_QUEUE_MAXSIZE

    def lossless_init(self, *args, **kwargs):
        if vcodec == "av1_nvenc":
            norm_args = tuple("libsvtav1" if a == "av1_nvenc" else a for a in args)
            norm_kwargs = dict(kwargs)
            if norm_kwargs.get("vcodec") == "av1_nvenc":
                norm_kwargs["vcodec"] = "libsvtav1"
            orig_init(self, *norm_args, **norm_kwargs)
            self._ofw_target_vcodec = "av1_nvenc"
        else:
            orig_init(self, *args, **kwargs)
            if vcodec is not None:
                self.vcodec = vcodec
        self.queue_maxsize = eff_maxsize
        _wrap_encoder_queues(self, eff_maxsize)
        if getattr(self, "vcodec", None) == "libsvtav1":
            if av1_preset is not None:
                self.preset = av1_preset
            if av1_threads is not None:
                self._ofw_av1_threads = int(av1_threads)

    cls.__init__ = lossless_init

    for mname, orig_fn in orig_methods.items():
        if mname in ("start_episode", "start_encoding", "start", "open"):

            def _make_start_wrap(fn):
                def _wrapped(self, *args, **kwargs):
                    target_ms = getattr(self, "queue_maxsize", eff_maxsize)
                    self._ofw_queue_factory_active = True
                    return _call_with_blocking_frame_queues(fn, target_ms, self, *args, **kwargs)

                return _wrapped

            setattr(cls, mname, _make_start_wrap(orig_fn))
        else:

            def _make_pre_wrap(fn):
                def _wrapped(self, *args, **kwargs):
                    if not getattr(self, "_ofw_queue_factory_active", False):
                        _wrap_encoder_queues(self, getattr(self, "queue_maxsize", eff_maxsize))
                    return fn(self, *args, **kwargs)

                return _wrapped

            setattr(cls, mname, _make_pre_wrap(orig_fn))


def restore_streaming_encoder(cls):
    """Restore methods patched by ``patch_streaming_encoder`` on `cls`."""
    orig_init = getattr(cls, "_ofw_orig_init", None)
    if orig_init is not None:
        cls.__init__ = orig_init
    orig_methods = getattr(cls, "_ofw_orig_methods", None) or {}
    for mname, orig_fn in orig_methods.items():
        setattr(cls, mname, orig_fn)


def is_wb19_state_keys(state_keys):
    """True when `state_keys` is the 19D fixed-base wholebody layout (`g1d_wb19`: waist + lift)."""
    keys = set(state_keys or ())
    return "waist_joint_state" in keys and "lift_joint_state" in keys


def patch_converter_wb19(converter):
    """Extend XPolicyLab's loaded LeRobot v3.0 converter in-memory to append 3D fixed-base body keys
    (`waist_joint_states` [2] + `lift_joint_states` [1]) after the 16D dual-arm vector (`g1d_wb19`)."""
    orig_dims = converter._dims_from_robot_action_info

    def dims_wb19(robot_action_dim_info):
        return [*orig_dims(robot_action_dim_info), 3]

    def motor_names_wb19(per_arm_dims):
        if len(per_arm_dims) == 3 and per_arm_dims[2] == 3:
            left = [f"left_joint_{i}" for i in range(per_arm_dims[0])]
            right = [f"right_joint_{i}" for i in range(per_arm_dims[1])]
            return [*left, *right, "waist_yaw", "waist_pitch", "lift_height"]
        return converter._orig_build_motor_names_from_dims(per_arm_dims)

    def extract_wb19(group):
        def _extract(data):
            vec = converter._concat_state_parts(
                [
                    ("left_arm_joint_states", converter._get_nested(data, group, "left_arm_joint_states")),
                    ("left_ee_joint_states", converter._get_nested(data, group, "left_ee_joint_states")),
                    ("right_arm_joint_states", converter._get_nested(data, group, "right_arm_joint_states")),
                    ("right_ee_joint_states", converter._get_nested(data, group, "right_ee_joint_states")),
                    ("waist_joint_states", converter._get_nested(data, group, "waist_joint_states")),
                    ("lift_joint_states", converter._get_nested(data, group, "lift_joint_states")),
                ],
                group,
            )
            if vec is not None:
                return vec
            raise ValueError(f"Cannot find {group} data")

        return _extract

    converter._orig_build_motor_names_from_dims = converter._build_motor_names_from_dims
    converter._dims_from_robot_action_info = dims_wb19
    converter._build_motor_names_from_dims = motor_names_wb19
    converter._extract_qpos = extract_wb19("state")
    converter._extract_action = extract_wb19("action")


def layout_key(quality):
    poses = {k: np.round(np.r_[p, q], 5).tolist() for k, (p, q) in sorted(quality["planned_poses"].items())}
    if quality.get("init_body_state"):
        poses["_init_body_state"] = {
            k: np.round(np.asarray(v, dtype=float), 4).tolist() for k, v in sorted(quality["init_body_state"].items())
        }
    return json.dumps(poses)


def _episode_twitch_reasons(
    hdf5_path,
    quality,
    *,
    window_s=twitch.TWITCH_WINDOW_S,
    rev_speed=twitch.TWITCH_REV_SPEED,
    max_rev_burst=twitch.TWITCH_REV_BURST,
    max_state_speed=twitch.TWITCH_STATE_SPEED_MAX,
    max_track_err=twitch.TWITCH_TRACK_ERR_MAX,
):
    motion_dict = quality.get("motion")
    default_params = window_s == twitch.TWITCH_WINDOW_S and rev_speed == twitch.TWITCH_REV_SPEED
    if default_params and twitch.has_twitch_metrics(motion_dict):
        return twitch.twitch_reasons(
            motion_dict,
            max_rev_burst=max_rev_burst,
            max_state_speed=max_state_speed,
            max_track_err=max_track_err,
        )
    if hdf5_path.is_file():
        _, reasons = twitch.check_hdf5_episode(
            hdf5_path,
            quality,
            window_s=window_s,
            rev_speed=rev_speed,
            max_rev_burst=max_rev_burst,
            max_state_speed=max_state_speed,
            max_track_err=max_track_err,
        )
        return reasons
    return []


def _episode_imaging_reasons(
    hdf5_path,
    quality,
    *,
    cameras=None,
    frames_per_episode=imaging_quality.DEFAULT_FRAMES_PER_EPISODE,
    camera_mode=imaging_quality.DEFAULT_CAMERA_MODE,
    preset=imaging_quality.DEFAULT_PRESET,
    whiteout_rules=imaging_quality._UNSET,
    max_white_clip=imaging_quality._UNSET,
    max_luma_mean=imaging_quality._UNSET,
    dimmed_min_p99=imaging_quality._UNSET,
    dimmed_min_ceil_clip=imaging_quality._UNSET,
    dimmed_max_luma_std=imaging_quality._UNSET,
    dimmed_max_sobel=imaging_quality._UNSET,
    max_black_clip=imaging_quality._UNSET,
    min_luma_mean=imaging_quality._UNSET,
    min_dynamic_range=imaging_quality._UNSET,
    min_luma_std=imaging_quality._UNSET,
    min_sharpness=imaging_quality._UNSET,
    min_sharpness_norm=imaging_quality._UNSET,
    min_bad_frame_ratio=imaging_quality.DEFAULT_MIN_BAD_FRAME_RATIO,
    wrist_safe=imaging_quality.DEFAULT_WRIST_SAFE,
):
    th_kwargs = dict(
        preset=preset,
        whiteout_rules=whiteout_rules,
        max_white_clip=max_white_clip,
        max_luma_mean=max_luma_mean,
        dimmed_min_p99=dimmed_min_p99,
        dimmed_min_ceil_clip=dimmed_min_ceil_clip,
        dimmed_max_luma_std=dimmed_max_luma_std,
        dimmed_max_sobel=dimmed_max_sobel,
        max_black_clip=max_black_clip,
        min_luma_mean=min_luma_mean,
        min_dynamic_range=min_dynamic_range,
        min_luma_std=min_luma_std,
        min_sharpness=min_sharpness,
        min_sharpness_norm=min_sharpness_norm,
    )
    imaging_dict = quality.get("imaging")
    has_hdf5 = hdf5_path.is_file()
    if imaging_quality.sidecar_supports_query(
        imaging_dict,
        cameras=cameras,
        available_cameras=quality.get("cameras"),
        frames_per_episode=frames_per_episode,
        min_bad_frame_ratio=min_bad_frame_ratio,
        has_hdf5=has_hdf5,
        **th_kwargs,
    ):
        return imaging_quality.imaging_reasons(
            imaging_dict,
            cameras=cameras,
            camera_mode=camera_mode,
            min_bad_frame_ratio=min_bad_frame_ratio,
            wrist_safe=wrist_safe,
            **th_kwargs,
        )
    if has_hdf5:
        _, reasons = imaging_quality.check_hdf5_episode(
            hdf5_path,
            quality,
            cameras=cameras,
            frames_per_episode=frames_per_episode,
            camera_mode=camera_mode,
            min_bad_frame_ratio=min_bad_frame_ratio,
            wrist_safe=wrist_safe,
            **th_kwargs,
        )
        return reasons
    return []


def _depth_schema_signature(quality):
    depth = quality.get("depth")
    if not depth:
        return None
    return {
        "cameras": list(depth.get("cameras") or ()),
        "unit": depth.get("unit", "m"),
        "dtype": depth.get("dtype", "float32"),
    }


def _affordance_2d_schema_signature(quality):
    aff = quality.get("affordance_2d")
    if not aff:
        return None
    return {
        "cameras": list(aff.get("cameras") or ()),
        "heatmap_hw": list(aff.get("heatmap_hw") or ()),
        "top_k": int(aff.get("top_k", 0)),
    }


def _effective_robot_model(quality):
    """Canonical robot_model for cross-batch checks; legacy 16-DoF Dex1-1 sidecars without the key map to 'g1d'."""
    model = quality.get("robot_model")
    if model:
        return str(model)
    if not quality.get("hand_joint_names") and _arm_ee_dims_from_quality(quality) == (8, 8):
        return "g1d"
    return None


def select(
    raws,
    count,
    *,
    filter_twitch=False,
    window_s=twitch.TWITCH_WINDOW_S,
    rev_speed=twitch.TWITCH_REV_SPEED,
    max_rev_burst=twitch.TWITCH_REV_BURST,
    max_state_speed=twitch.TWITCH_STATE_SPEED_MAX,
    max_track_err=twitch.TWITCH_TRACK_ERR_MAX,
    filter_imaging=False,
    imaging_preset=imaging_quality.DEFAULT_PRESET,
    imaging_cameras=None,
    imaging_frames_per_episode=imaging_quality.DEFAULT_FRAMES_PER_EPISODE,
    imaging_camera_mode=imaging_quality.DEFAULT_CAMERA_MODE,
    whiteout_rules=imaging_quality._UNSET,
    max_white_clip=imaging_quality._UNSET,
    max_luma_mean=imaging_quality._UNSET,
    dimmed_min_p99=imaging_quality._UNSET,
    dimmed_min_ceil_clip=imaging_quality._UNSET,
    dimmed_max_luma_std=imaging_quality._UNSET,
    dimmed_max_sobel=imaging_quality._UNSET,
    max_black_clip=imaging_quality._UNSET,
    min_luma_mean=imaging_quality._UNSET,
    min_dynamic_range=imaging_quality._UNSET,
    min_luma_std=imaging_quality._UNSET,
    min_sharpness=imaging_quality._UNSET,
    min_sharpness_norm=imaging_quality._UNSET,
    min_bad_frame_ratio=imaging_quality.DEFAULT_MIN_BAD_FRAME_RATIO,
    wrist_safe=imaging_quality.DEFAULT_WRIST_SAFE,
):
    """[(hdf5, quality)]: the first `count` accepted episodes (run, seed folder, then layout order) with distinct
    layouts, grouped by env config in name order (the converter's order)."""
    chosen, keys, skipped_twitch, skipped_imaging = [], set(), 0, 0
    for sidecar in (p for raw in raws for p in sorted(raw.glob("seed*/episode_*.json"))):
        quality = json.loads(sidecar.read_text())
        if not quality["accepted"]:
            continue
        if not quality["hold_frames"] <= quality["stable_frames"] <= quality["frames"]:
            raise ValueError(f"Inconsistent acceptance evidence: {sidecar}")
        hdf5_path = sidecar.with_suffix(".hdf5")
        if filter_twitch and _episode_twitch_reasons(
            hdf5_path,
            quality,
            window_s=window_s,
            rev_speed=rev_speed,
            max_rev_burst=max_rev_burst,
            max_state_speed=max_state_speed,
            max_track_err=max_track_err,
        ):
            skipped_twitch += 1
            continue
        if filter_imaging and _episode_imaging_reasons(
            hdf5_path,
            quality,
            cameras=imaging_cameras,
            frames_per_episode=imaging_frames_per_episode,
            camera_mode=imaging_camera_mode,
            preset=imaging_preset,
            whiteout_rules=whiteout_rules,
            max_white_clip=max_white_clip,
            max_luma_mean=max_luma_mean,
            dimmed_min_p99=dimmed_min_p99,
            dimmed_min_ceil_clip=dimmed_min_ceil_clip,
            dimmed_max_luma_std=dimmed_max_luma_std,
            dimmed_max_sobel=dimmed_max_sobel,
            max_black_clip=max_black_clip,
            min_luma_mean=min_luma_mean,
            min_dynamic_range=min_dynamic_range,
            min_luma_std=min_luma_std,
            min_sharpness=min_sharpness,
            min_sharpness_norm=min_sharpness_norm,
            min_bad_frame_ratio=min_bad_frame_ratio,
            wrist_safe=wrist_safe,
        ):
            skipped_imaging += 1
            continue
        key = (quality["env_cfg"], layout_key(quality))
        if key in keys:
            continue
        keys.add(key)
        chosen.append((hdf5_path, quality))
        if count > 0 and len(chosen) == count:
            break
    else:
        if count <= 0:
            if not chosen:
                raise ValueError(f"Only 0 accepted episodes with distinct layouts in {raws}")
        else:
            skip_parts = []
            if skipped_twitch:
                skip_parts.append(f"{skipped_twitch} twitching")
            if skipped_imaging:
                skip_parts.append(f"{skipped_imaging} bad-imaging")
            extra = f" (skipped {', '.join(skip_parts)})" if skip_parts else ""
            raise ValueError(
                f"Only {len(chosen)} accepted episodes with distinct layouts in {raws}{extra}; need {count}"
            )
    if skipped_twitch:
        print(f"export.select: skipped {skipped_twitch} twitching episodes", flush=True)
    if skipped_imaging:
        print(f"export.select: skipped {skipped_imaging} bad-imaging episodes", flush=True)
    _check_chosen_consistency(chosen)
    return sorted(chosen, key=lambda c: c[1]["env_cfg"])


def _check_chosen_consistency(chosen):
    """Ensure all chosen episodes share the same task, schema, robot model, depth, affordance_2d, and tactile spec."""
    mixed = [k for k in SAME if len({json.dumps(q.get(k)) for _, q in chosen}) > 1]
    if len({json.dumps(_depth_schema_signature(q), sort_keys=True) for _, q in chosen}) > 1:
        mixed.append("depth")
    if len({json.dumps(_affordance_2d_schema_signature(q), sort_keys=True) for _, q in chosen}) > 1:
        mixed.append("affordance_2d")
    if len({json.dumps(_effective_robot_model(q)) for _, q in chosen}) > 1:
        mixed.append("robot_model")
    if len({_arm_ee_dims_from_quality(q) for _, q in chosen}) > 1:
        mixed.append("state_dims")
    if len({json.dumps(q.get("tactile"), sort_keys=True) for _, q in chosen}) > 1:
        mixed.append("tactile")
    if mixed:
        raise ValueError(f"Episodes disagree on {mixed}")


def _resolve_av1_threads(av1_threads, workers, cameras):
    """Resolve effective SVT-AV1 `lp` thread limit (`None`=auto, `0`=uncapped, `>=1`=explicit)."""
    if av1_threads is None:
        return compute_av1_threads(workers, cameras)
    val = int(av1_threads)
    if val < 0:
        raise ValueError(f"--av1-threads must be >= 0, got {av1_threads!r}")
    return None if val == 0 else val


def _apply_dataset_config_overrides(converter, *, vcodec=DEFAULT_VCODEC, img_procs=None, img_threads=None):
    """Update converter.DEFAULT_DATASET_CONFIG for codec and scaled image writer concurrency."""
    cfg = getattr(converter, "DEFAULT_DATASET_CONFIG", None)
    if cfg is None:
        return
    updates = {}
    if vcodec == "h264_nvenc" and hasattr(cfg, "vcodec"):
        updates["vcodec"] = "h264_nvenc"
    if img_procs is not None and hasattr(cfg, "image_writer_processes"):
        updates["image_writer_processes"] = int(img_procs)
    if img_threads is not None and hasattr(cfg, "image_writer_threads"):
        updates["image_writer_threads"] = int(img_threads)
    if not updates:
        return
    if dataclasses.is_dataclass(cfg):
        converter.DEFAULT_DATASET_CONFIG = dataclasses.replace(cfg, **updates)
    else:
        for k, v in updates.items():
            setattr(cfg, k, v)


def _convert_legacy(
    pattern,
    name,
    episodes,
    output,
    av1_preset=DEFAULT_AV1_PRESET,
    cameras=None,
    state_keys=None,
    action_keys=None,
    wb19=False,
    depth_cameras=None,
    *,
    av1_threads=None,
    vcodec=DEFAULT_VCODEC,
    depth_png_compress_level=DEFAULT_DEPTH_PNG_COMPRESS_LEVEL,
    staging_root=None,
    image_writer_processes=None,
    image_writer_threads=None,
):
    """Legacy XPolicyLab + patch_converter path (enabled via ``OFW_EXPORT_LEGACY=1`` for rollback)."""
    _check_vcodec_available(vcodec)
    eff_av1_threads = _resolve_av1_threads(av1_threads, 1, cameras) if vcodec == "libsvtav1" else None
    os.environ["HF_LEROBOT_HOME"] = str(output)  # read by lerobot at import
    spec = importlib.util.spec_from_file_location("transform_lerobot_v30_format", CONVERTER)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    # It roots data/ and env_cfg/ at its own resolved path, which is another checkout when XPolicyLab is a symlink
    # (as in server run dirs): pin both to this repo (or scratch staging_root when provided).
    converter.DATA_ROOT = Path(staging_root) if staging_root is not None else (ROOT / "data")
    converter.ENV_CFG_ROOT = ROOT / "env_cfg"
    converter.ROBOT_INFO_PATH = ROOT / "env_cfg/robot/_robot_info.json"
    if wb19 and not state_keys:
        state_keys = list(NATIVE_WHOLEBODY_STATE_KEYS)
    if image_writer_processes is None and image_writer_threads is None:
        image_writer_processes, image_writer_threads = compute_image_writer_budget(1, has_depth=bool(depth_cameras))
    _apply_dataset_config_overrides(
        converter,
        vcodec=vcodec,
        img_procs=image_writer_processes,
        img_threads=image_writer_threads,
    )
    patch_converter(
        converter, cameras=cameras, state_keys=state_keys, action_keys=action_keys, depth_cameras=depth_cameras
    )
    from lerobot.datasets.video_utils import StreamingVideoEncoder

    av_mod = None
    prev_av_open = None
    prev_encoder_init = StreamingVideoEncoder.__init__
    prev_pil_save = None
    pil_image_cls = None
    if depth_cameras:
        from PIL import Image

        pil_image_cls = Image.Image
        prev_pil_save = pil_image_cls.save
        patch_depth_png_compress_level(depth_png_compress_level)
    # LeRobot's streaming encoder drops a frame whenever its 30-frame queue stays full for 0.1 s (it only logs), which
    # shifts every later frame of that video. Bounded blocking queues (maxsize=64) never drop frames while keeping RAM
    # strictly capped, and preset 8 avoids SVT-AV1 preset 12's 16x16 dark-block wrist-camera artifacts.
    patch_streaming_encoder(
        StreamingVideoEncoder,
        av1_preset=av1_preset,
        av1_threads=eff_av1_threads,
        vcodec=vcodec if vcodec != DEFAULT_VCODEC else None,
    )
    if eff_av1_threads or vcodec == "av1_nvenc":
        try:
            import av

            av_mod = av
            prev_av_open = av.open
            patch_av_encoder_options(av, av1_threads=eff_av1_threads, vcodec=vcodec)
        except ImportError:
            pass
    sys.argv = [str(CONVERTER), pattern, "--repo_id", name, "--max_episode", str(episodes)]
    try:
        converter.main()
    finally:
        restore_streaming_encoder(StreamingVideoEncoder)
        StreamingVideoEncoder.__init__ = prev_encoder_init
        if av_mod is not None and prev_av_open is not None:
            av_mod.open = prev_av_open
        if pil_image_cls is not None and prev_pil_save is not None:
            pil_image_cls.save = prev_pil_save


def convert(
    pattern,
    name,
    episodes,
    output,
    av1_preset=DEFAULT_AV1_PRESET,
    cameras=None,
    state_keys=None,
    action_keys=None,
    wb19=False,
    depth_cameras=None,
    *,
    av1_threads=None,
    vcodec=DEFAULT_VCODEC,
    depth_png_compress_level=DEFAULT_DEPTH_PNG_COMPRESS_LEVEL,
    staging_root=None,
    image_writer_processes=None,
    image_writer_threads=None,
):
    """Run the native BZF LeRobot v3.0 exporter on <staging_root>/<pattern>, writing <output>/<name>.

    Set ``OFW_EXPORT_LEGACY=1`` to roll back to the legacy ``XPolicyLab`` + ``patch_converter`` path.
    """
    if os.environ.get("OFW_EXPORT_LEGACY") == "1":
        return _convert_legacy(
            pattern,
            name,
            episodes,
            output,
            av1_preset=av1_preset,
            cameras=cameras,
            state_keys=state_keys,
            action_keys=action_keys,
            wb19=wb19,
            depth_cameras=depth_cameras,
            av1_threads=av1_threads,
            vcodec=vcodec,
            depth_png_compress_level=depth_png_compress_level,
            staging_root=staging_root,
            image_writer_processes=image_writer_processes,
            image_writer_threads=image_writer_threads,
        )

    from scripts.datagen import _lerobot_exporter

    _check_vcodec_available(vcodec)
    os.environ["HF_LEROBOT_HOME"] = str(output)  # must precede any lerobot import
    depth_video.install_lerobot_depth_video_patch()
    eff_av1_threads = _resolve_av1_threads(av1_threads, 1, cameras) if vcodec == "libsvtav1" else None
    if wb19 and not state_keys:
        state_keys = list(NATIVE_WHOLEBODY_STATE_KEYS)
    if image_writer_processes is None:
        image_writer_processes = 0
    if image_writer_threads is None:
        image_writer_threads = 0
    data_root = Path(staging_root) if staging_root is not None else (ROOT / "data")

    from lerobot.datasets.video_utils import StreamingVideoEncoder

    av_mod = None
    prev_av_open = None
    prev_encoder_init = StreamingVideoEncoder.__init__
    patch_streaming_encoder(
        StreamingVideoEncoder,
        av1_preset=av1_preset,
        av1_threads=eff_av1_threads,
        vcodec=vcodec if vcodec != DEFAULT_VCODEC else None,
    )
    if eff_av1_threads or vcodec == "av1_nvenc":
        try:
            import av

            av_mod = av
            prev_av_open = av.open
            patch_av_encoder_options(av, av1_threads=eff_av1_threads, vcodec=vcodec)
        except ImportError:
            pass
    try:
        return _lerobot_exporter.convert_native(
            pattern,
            name,
            episodes,
            Path(output),
            data_root=data_root,
            env_cfg_root=ROOT / "env_cfg",
            robot_info_path=ROOT / "env_cfg/robot/_robot_info.json",
            cameras=cameras,
            state_keys=state_keys,
            action_keys=action_keys,
            depth_cameras=depth_cameras,
            vcodec=vcodec,
            image_writer_processes=image_writer_processes,
            image_writer_threads=image_writer_threads,
        )
    finally:
        restore_streaming_encoder(StreamingVideoEncoder)
        StreamingVideoEncoder.__init__ = prev_encoder_init
        if av_mod is not None and prev_av_open is not None:
            av_mod.open = prev_av_open


def _convert_shard_job(job_kwargs):
    """Top-level picklable entrypoint for shard worker processes with single-threaded BLAS/OpenMP."""
    for env_key, env_val in _WORKER_BLAS_ENV.items():
        os.environ[env_key] = env_val
    try:
        convert(**job_kwargs)
    finally:
        gc.collect()


def stage(staging, task, chosen):
    """<staging>/<task>/<env_cfg>/data/episode_<i>.hdf5 links to `chosen`, the converter's input."""
    for env_cfg in sorted({q["env_cfg"] for _, q in chosen}):
        inputs = staging / task / env_cfg / "data"
        inputs.mkdir(parents=True)
        for index, (path, _) in enumerate(c for c in chosen if c[1]["env_cfg"] == env_cfg):
            (inputs / f"episode_{index:06d}.hdf5").symlink_to(path.resolve())


def shard_slices(count, shards):
    """Contiguous [start, end) slices of `count` episodes for `shards` converters; joined in order they keep
    `chosen`'s order (env configs in name order, as the single converter takes them)."""
    size = -(-count // shards)
    return [(i, min(i + size, count)) for i in range(0, count, size)]


def _dir_is_writable(path):
    """Return True if `path` exists as a writable dir, or if its nearest existing parent can create it."""
    p = Path(path)
    cur = p
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent
    return cur.is_dir() and os.access(cur, os.W_OK | os.X_OK)


def _resolve_staging_root(name, output, *, scratch=None, staging_dir=None, root=None):
    """Pick a writable staging root for HDF5 symlinks without assuming `ROOT / 'data'` is writable.

    Returns ``(staging_root, ephemeral_parent)`` where ``ephemeral_parent=True`` means the caller owns and should
    ``shutil.rmtree(staging_root)`` on cleanup (instead of only removing ``staging_root / name``).
    """
    if staging_dir is not None:
        return Path(staging_dir).resolve(), False
    if scratch is not None:
        return Path(scratch).resolve() / f"_staging_{name}", True
    base_root = Path(root) if root is not None else ROOT
    default_data = base_root / "data"
    if _dir_is_writable(default_data):
        return default_data, False
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    for env_var in ("OFW_JOB_DIR", "TMPDIR"):
        cand_raw = os.environ.get(env_var, "").strip()
        if cand_raw:
            cand = Path(cand_raw)
            if cand.is_dir() and os.access(cand, os.W_OK | os.X_OK):
                return cand / f"_ofw_staging_{name}_{os.getpid()}", True
    node_scratch = Path("/scratch/tmp") / user
    if node_scratch.is_dir() and os.access(node_scratch, os.W_OK | os.X_OK):
        return node_scratch / f"_ofw_staging_{name}_{os.getpid()}", True
    return Path(output).resolve() / f".staging_{name}", True


def convert_shards(
    name,
    task,
    chosen,
    output,
    shards,
    workers,
    av1_preset=DEFAULT_AV1_PRESET,
    wb19=False,
    depth_cameras=None,
    *,
    av1_threads=None,
    vcodec=DEFAULT_VCODEC,
    depth_png_compress_level=DEFAULT_DEPTH_PNG_COMPRESS_LEVEL,
    scratch=None,
    staging_root=None,
):
    """The converter on contiguous slices of `chosen`, `workers` at a time, joined into <output>/<name> by LeRobot's
    aggregate_datasets (as rsi_release.convert). The converter's encoder queues are unbounded, so a converter's memory
    grows with its slice (5056 episodes in 48 slices on 96 cores passed 400 GB): keep slices short."""
    _check_vcodec_available(vcodec)
    output = Path(output)
    scratch_path = Path(scratch) if scratch is not None else None
    work = (scratch_path / f"{name}.shards") if scratch_path is not None else (output / f"{name}.shards")
    if staging_root is not None:
        eff_staging_root = Path(staging_root)
        ephemeral_staging = False
    else:
        eff_staging_root, ephemeral_staging = _resolve_staging_root(name, output, scratch=scratch_path)
    cameras = chosen[0][1].get("cameras")
    state_keys = chosen[0][1].get("state_keys")
    action_keys = chosen[0][1].get("action_keys")
    slices = shard_slices(len(chosen), shards)
    eff_workers = min(max(1, int(workers)), len(slices))
    eff_av1_threads = _resolve_av1_threads(av1_threads, eff_workers, cameras) if vcodec == "libsvtav1" else None
    # Pass explicit integer (0 = uncapped) into worker so convert() does not re-compute as workers=1.
    worker_av1_threads = 0 if eff_av1_threads is None else eff_av1_threads
    if os.environ.get("OFW_EXPORT_LEGACY") == "1":
        img_procs, img_threads = compute_image_writer_budget(eff_workers, has_depth=bool(depth_cameras))
    else:
        img_procs, img_threads = 0, 0
    names, jobs = [], []
    try:
        for k, (start, end) in enumerate(slices):
            shard_name = f"{name}_shard{k:03d}"
            names.append(shard_name)
            stage(eff_staging_root / shard_name, task, chosen[start:end])
            jobs.append(
                dict(
                    pattern=f"{shard_name}.{task}.*",
                    name=shard_name,
                    episodes=end - start,
                    output=work,
                    av1_preset=av1_preset,
                    cameras=cameras,
                    state_keys=state_keys,
                    action_keys=action_keys,
                    wb19=wb19,
                    depth_cameras=depth_cameras,
                    av1_threads=worker_av1_threads,
                    vcodec=vcodec,
                    depth_png_compress_level=depth_png_compress_level,
                    staging_root=eff_staging_root,
                    image_writer_processes=img_procs,
                    image_writer_threads=img_threads,
                )
            )
        # Not multiprocessing.Pool: its daemonic workers cannot start LeRobot's image writer processes.
        # Bounded blocking encoder queues cap per-shard RAM, so workers can safely reuse imports across shards.
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(eff_workers, mp_context=spawn) as pool:
            list(pool.map(_convert_shard_job, jobs))
        depth_video.install_lerobot_depth_video_patch()
        from lerobot.datasets.aggregate import aggregate_datasets

        aggregate_datasets(names, name, roots=[work / n for n in names], aggr_root=output / name)
        shutil.rmtree(work, ignore_errors=True)
    finally:
        for n in names:
            shutil.rmtree(eff_staging_root / n, ignore_errors=True)
        if ephemeral_staging:
            shutil.rmtree(eff_staging_root, ignore_errors=True)


def _verify_frame_picks(n, verify_frames=DEFAULT_VERIFY_FRAMES):
    """Frame indices within an episode of length `n` checked during verification."""
    n = int(n)
    if n <= 0:
        return []
    k = max(1, min(int(verify_frames), n))
    if k == 1:
        return [0]
    if k == 2:
        return sorted({0, n - 1})
    picks = {int(i) for i in np.linspace(0, n - 1, k).round()} | {0, n - 1}
    if k >= 3:
        picks.add(n // 2)
    return sorted(picks)


def _select_verify_episodes(chosen, verify_sample=None):
    """Select episode indices for frame-level verification (all by default; stratified deterministic sample if set)."""
    total = len(chosen)
    if verify_sample is None or int(verify_sample) <= 0 or int(verify_sample) >= total:
        return list(range(total))
    k = int(verify_sample)
    if k == 1:
        return [0]
    selected = {0, total - 1}
    # Ensure every env_cfg group gets at least one representative when budget allows.
    by_env = {}
    for idx, (_, q) in enumerate(chosen):
        by_env.setdefault(q.get("env_cfg", ""), []).append(idx)
    for idxs in by_env.values():
        if len(selected) >= k:
            break
        mid = idxs[len(idxs) // 2]
        selected.add(mid)
    if len(selected) < k:
        for pos in np.linspace(0, total - 1, k).round().astype(int).tolist():
            selected.add(int(pos))
            if len(selected) >= k:
                break
    if len(selected) < k:
        for idx in range(total):
            selected.add(idx)
            if len(selected) >= k:
                break
    return sorted(selected)


def _pa_leaf_numpy_dtype(pa_type):
    """Map a (possibly nested list) PyArrow type to its leaf NumPy dtype."""
    import pyarrow as pa

    cur = pa_type
    while pa.types.is_list(cur) or pa.types.is_large_list(cur) or pa.types.is_fixed_size_list(cur):
        cur = cur.value_type
    return cur.to_pandas_dtype()


def _decode_parquet_depth_cell(cell, dataset_dir):
    """Decode a Parquet HuggingFace Image cell (`{'bytes': ..., 'path': ...}` or path/bytes) into 2D uint16 mm."""
    from PIL import Image

    if isinstance(cell, dict):
        raw_bytes = cell.get("bytes")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return decode_lerobot_depth_uint16(img)
        rel_path = cell.get("path")
        if rel_path:
            p = Path(rel_path)
            if not p.is_absolute():
                p = Path(dataset_dir) / p
            with Image.open(p) as img:
                return decode_lerobot_depth_uint16(img)
    elif isinstance(cell, bytes | bytearray):
        with Image.open(io.BytesIO(cell)) as img:
            return decode_lerobot_depth_uint16(img)
    elif isinstance(cell, str | os.PathLike):
        p = Path(cell)
        if not p.is_absolute():
            p = Path(dataset_dir) / p
        with Image.open(p) as img:
            return decode_lerobot_depth_uint16(img)
    return decode_lerobot_depth_uint16(cell)


def _configure_decode_stream(stream, thread_count):
    if thread_count is None:
        return
    try:
        stream.thread_type = "AUTO"
    except Exception:
        pass
    try:
        stream.thread_count = int(thread_count)
    except Exception:
        pass


def _decode_video_sequential_target(video_path, target_ts, fps_f, tol, thread_count):
    """Reopen `video_path` and linearly decode from start to recover a single target timestamp."""
    import av

    best_pts = None
    best_rgb = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        _configure_decode_stream(stream, thread_count)
        tb = float(stream.time_base) if getattr(stream, "time_base", None) is not None else None
        cur_pts = None
        for idx, frm in enumerate(container.decode(stream)):
            pts_val = frm.pts if frm.pts is not None else frm.dts
            if pts_val is not None and tb is not None:
                cur_pts = float(pts_val) * tb
            else:
                cur_pts = idx / fps_f
            if abs(cur_pts - target_ts) <= tol and (
                best_pts is None or abs(cur_pts - target_ts) < abs(best_pts - target_ts)
            ):
                best_pts = cur_pts
                best_rgb = frm.to_ndarray(format="rgb24")
            if cur_pts > target_ts + tol:
                break
    return best_rgb


def _stream_decode_video_frames(video_path, targets, fps, *, thread_count=1, seek_gap_s=None):
    """Decode requested `(req_id, target_ts)` pairs from `video_path` in a single forward pass.

    Streams sequentially across nearby timestamps and uses backward keyframe seek when jumping across gaps
    (automatically disabling seeks if a long-GOP video keeps landing on an earlier keyframe).
    """
    import av

    if not targets:
        return {}
    ordered = sorted(targets, key=lambda x: x[1])
    fps_f = float(fps)
    half_frame = 0.5 / fps_f
    tol = max(1e-3, 0.55 / fps_f)
    if seek_gap_s is None:
        seek_gap_s = max(0.5, 15.0 / fps_f)

    results = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        _configure_decode_stream(stream, thread_count)
        raw_tb = getattr(stream, "time_base", None)
        time_base = float(raw_tb) if raw_tb is not None else None
        seek_enabled = time_base is not None
        frame_iter = container.decode(stream)
        cur_pts = None
        cur_frame = None
        eof = False
        last_seek_first_pts = None

        def _advance():
            nonlocal cur_pts, cur_frame, eof
            try:
                frm = next(frame_iter)
            except StopIteration:
                eof = True
                cur_frame = None
                return False
            pts_val = frm.pts if frm.pts is not None else frm.dts
            if pts_val is not None and time_base is not None:
                cur_pts = float(pts_val) * time_base
            else:
                cur_pts = 0.0 if cur_pts is None else cur_pts + 1.0 / fps_f
            cur_frame = frm
            return True

        def _seek_to(target_ts):
            nonlocal frame_iter, cur_pts, cur_frame, eof, seek_enabled, last_seek_first_pts
            prev_pts = cur_pts
            seek_pts = max(0, int(max(0.0, target_ts - 0.5 / fps_f) / time_base))
            container.seek(seek_pts, stream=stream, backward=True)
            frame_iter = container.decode(stream)
            cur_pts = None
            cur_frame = None
            eof = False
            if not _advance():
                return
            if (prev_pts is not None and cur_pts <= prev_pts + 1e-6) or (
                last_seek_first_pts is not None and cur_pts <= last_seek_first_pts + 1e-6
            ):
                # Long-GOP or no-op seek landed back on an already-passed keyframe; switch to sequential stepping.
                seek_enabled = False
            last_seek_first_pts = cur_pts

        for req_id, target_ts in ordered:
            if seek_enabled:
                if cur_pts is None:
                    if target_ts > seek_gap_s:
                        _seek_to(target_ts)
                elif target_ts - cur_pts > seek_gap_s:
                    _seek_to(target_ts)
                elif cur_pts > target_ts + tol:
                    _seek_to(max(0.0, target_ts - 1.0))

            best_pts = None
            best_rgb = None

            if cur_frame is not None and abs(cur_pts - target_ts) <= tol:
                best_pts = cur_pts
                best_rgb = cur_frame.to_ndarray(format="rgb24")

            while not eof and (cur_pts is None or cur_pts < target_ts - half_frame):
                if not _advance():
                    break
                if abs(cur_pts - target_ts) <= tol and (
                    best_pts is None or abs(cur_pts - target_ts) < abs(best_pts - target_ts)
                ):
                    best_pts = cur_pts
                    best_rgb = cur_frame.to_ndarray(format="rgb24")

            if cur_frame is not None and abs(cur_pts - target_ts) <= tol:
                if best_pts is None or abs(cur_pts - target_ts) < abs(best_pts - target_ts):
                    best_pts = cur_pts
                    best_rgb = cur_frame.to_ndarray(format="rgb24")

            if best_rgb is None:
                # Reopen cleanly and scan linearly in case a container's seek table overshot or failed.
                best_rgb = _decode_video_sequential_target(video_path, target_ts, fps_f, tol, thread_count)

            if best_rgb is None:
                raise ValueError(
                    f"Video {video_path}: could not decode frame near timestamp {target_ts:.4f}s "
                    f"(last decoded pts={cur_pts})"
                )
            results[req_id] = best_rgb
    return results


def _ensure_2d_rows(arr):
    a = np.asarray(arr)
    return a[:, None] if a.ndim == 1 else a


def _read_hdf5_pick_refs(
    path,
    quality,
    picks,
    *,
    episode_index=None,
    include_state=True,
    cameras=None,
    depth_map=None,
    include_tactile=True,
):
    """Read only the sampled `picks` rows from one raw HDF5 episode (avoids full-episode array copies)."""
    import h5py

    prefix = f"Episode {episode_index} ({path})" if episode_index is not None else str(path)
    refs = {}
    with h5py.File(path, "r") as f:
        if include_state:
            s_keys = list(quality.get("state_keys") or STANDARD_STATE_KEYS)
            a_keys = action_keys_of(quality)
            s_parts = [_ensure_2d_rows(f[f"state/{k}s"][picks]) for k in s_keys]
            a_parts = [_ensure_2d_rows(f[f"action/{k}s"][picks]) for k in a_keys]
            state = np.concatenate(s_parts, axis=1)
            action = np.concatenate(a_parts, axis=1)
            if quality.get("state_dims"):
                expected_state_dim = sum(int(quality["state_dims"][k]) for k in s_keys)
                if state.shape[1] != expected_state_dim:
                    raise ValueError(f"{prefix} state dim {state.shape[1]} != {expected_state_dim}")
                a_dims = quality.get("action_dims") or quality["state_dims"]
                expected_action_dim = sum(int(a_dims[k]) for k in a_keys)
                if action.shape[1] != expected_action_dim:
                    raise ValueError(f"{prefix} action dim {action.shape[1]} != {expected_action_dim}")
            refs["state"] = state
            refs["action"] = action
        if cameras:
            refs["jpegs"] = {cam: [f[f"vision/{cam}/colors"][i] for i in picks] for cam in cameras}
        if depth_map:
            pick_list = [int(i) for i in picks]
            refs["depth"] = {
                raw_cam: (
                    "mm",
                    list(depth_video.read_hdf5_depth_uint16(f[f"vision/{raw_cam}/depths"], indices=pick_list)),
                )
                for raw_cam in depth_map.values()
            }
        if include_tactile:
            tactile_ref = {}
            for lr_key, h5_key in (
                ("observation.tactile.physx_elastomer_force_n", f"{TACTILE_PHYSX_GROUP}/force_world_n"),
                ("observation.tactile.physx_elastomer_force_norm_n", f"{TACTILE_PHYSX_GROUP}/force_norm_n"),
                ("observation.tactile.official_tacmap_depth_m", f"{TACTILE_TACMAP_GROUP}/depth_m"),
                ("observation.tactile.official_tacmap_depth_uint8", f"{TACTILE_TACMAP_GROUP}/depth_uint8"),
            ):
                if h5_key in f:
                    tactile_ref[lr_key] = [f[h5_key][i] for i in picks]
            refs["tactile"] = tactile_ref
    return refs


def _select_parquet_row_groups(pf, needed_rows):
    """Return the subset of row-group indices in `pf` whose `index` column can contain any row in `needed_rows`."""
    if not needed_rows or pf.num_row_groups <= 1:
        return list(range(pf.num_row_groups))
    idx_col_i = -1
    rg0 = pf.metadata.row_group(0)
    for leaf_i in range(pf.metadata.num_columns):
        if rg0.column(leaf_i).path_in_schema == "index":
            idx_col_i = leaf_i
            break
    needed_rgs = []
    for rg in range(pf.num_row_groups):
        stats = pf.metadata.row_group(rg).column(idx_col_i).statistics if idx_col_i >= 0 else None
        if stats is not None and stats.has_min_max:
            lo, hi = int(stats.min), int(stats.max)
            if any(lo <= r <= hi for r in needed_rows):
                needed_rgs.append(rg)
        else:
            idx_arr = pf.read_row_group(rg, columns=["index"]).column("index").to_numpy()
            if len(idx_arr) > 0:
                lo, hi = int(idx_arr.min()), int(idx_arr.max())
                if any(lo <= r <= hi for r in needed_rows):
                    needed_rgs.append(rg)
    return needed_rgs


def _verify_parquet_file_job(job):
    """Verify tabular state/action/tactile/depth frames stored in one Parquet file (top-level picklable)."""
    import pyarrow.parquet as pq

    dataset_dir, parquet_path, ep_specs, depth_map = job
    pf = pq.ParquetFile(parquet_path)
    schema_names = set(pf.schema_arrow.names)
    base_cols = ["index", "episode_index", "frame_index", "observation.state", "action"]
    depth_cols = [f"{DEPTH_FEATURE_PREFIX}{lr_cam}" for lr_cam in depth_map]
    tactile_cols = [
        k
        for k in (
            "observation.tactile.physx_elastomer_force_n",
            "observation.tactile.physx_elastomer_force_norm_n",
            "observation.tactile.official_tacmap_depth_m",
            "observation.tactile.official_tacmap_depth_uint8",
        )
        if k in schema_names
    ]
    light_cols = [c for c in (*base_cols, *tactile_cols) if c in schema_names]
    present_depth_cols = [c for c in depth_cols if c in schema_names]
    needed_rows = {start + rel for _, _, _, start, picks in ep_specs for rel in picks}
    needed_rgs = _select_parquet_row_groups(pf, needed_rows)
    if not needed_rgs:
        index, path, _, start, picks = ep_specs[0]
        missing_row = start + (picks[0] if picks else 0)
        raise ValueError(f"Episode {index} ({path}) global row {missing_row} missing from {parquet_path}")
    table = pf.read_row_groups(needed_rgs, columns=light_cols)
    global_indices = table.column("index").to_numpy()
    row_lookup = {int(g): pos for pos, g in enumerate(global_indices)}
    ep_idx_col = table.column("episode_index").to_numpy()
    fr_idx_col = table.column("frame_index").to_numpy()
    state_col = table.column("observation.state")
    action_col = table.column("action")
    tactile_dtypes = {k: _pa_leaf_numpy_dtype(table.schema.field(k).type) for k in tactile_cols}
    tactile_col_arrays = {k: table.column(k) for k in tactile_cols}

    # Stream heavy 16-bit depth PNG columns in small batches and retain only requested global rows.
    depth_cells: dict[str, dict[int, object]] = {c: {} for c in present_depth_cols}
    if present_depth_cols and needed_rows:
        remaining = set(needed_rows)
        for batch in pf.iter_batches(batch_size=32, row_groups=needed_rgs, columns=["index", *present_depth_cols]):
            b_idx = batch.column("index").to_numpy()
            if len(b_idx) == 0:
                continue
            lo, hi = int(b_idx.min()), int(b_idx.max())
            if not any(lo <= r <= hi for r in remaining):
                continue
            b_cols = [batch.column(c) for c in present_depth_cols]
            for pos, g_val in enumerate(b_idx):
                g_int = int(g_val)
                if g_int in remaining:
                    for c_name, col_arr in zip(present_depth_cols, b_cols):
                        depth_cells[c_name][g_int] = col_arr[pos].as_py()
                    remaining.discard(g_int)
            if not remaining:
                break

    for index, path, quality, start, picks in ep_specs:
        refs = _read_hdf5_pick_refs(
            path,
            quality,
            picks,
            episode_index=index,
            include_state=True,
            cameras=None,
            depth_map=depth_map,
            include_tactile=bool(tactile_cols),
        )
        state = refs["state"]
        action = refs["action"]
        depth_ref = refs.get("depth") or {}
        tactile_ref = refs.get("tactile") or {}
        for which, relative in enumerate(picks):
            global_row = start + relative
            if global_row not in row_lookup:
                raise ValueError(f"Episode {index} ({path}) global row {global_row} missing from {parquet_path}")
            pos = row_lookup[global_row]
            assert int(ep_idx_col[pos]) == index and int(fr_idx_col[pos]) == relative
            np.testing.assert_allclose(np.asarray(state_col[pos].as_py(), dtype=np.float32), state[which], atol=1e-6)
            np.testing.assert_allclose(np.asarray(action_col[pos].as_py(), dtype=np.float32), action[which], atol=1e-6)
            for lr_key, expected_rows in tactile_ref.items():
                if lr_key in tactile_dtypes:
                    actual = np.asarray(tactile_col_arrays[lr_key][pos].as_py(), dtype=tactile_dtypes[lr_key])
                    expected = np.asarray(expected_rows[which])
                    if actual.dtype != expected.dtype:
                        raise ValueError(
                            f"Episode {index} ({path}) {lr_key} frame {relative}: "
                            f"dtype {actual.dtype} != {expected.dtype}"
                        )
                    np.testing.assert_allclose(actual, expected, atol=1e-6)
            for lr_cam, raw_cam in depth_map.items():
                d_key = f"{DEPTH_FEATURE_PREFIX}{lr_cam}"
                if d_key not in depth_cells or global_row not in depth_cells[d_key]:
                    raise ValueError(f"Episode {index} ({path}) missing depth frame {d_key}")
                actual_u16 = _decode_parquet_depth_cell(depth_cells[d_key][global_row], dataset_dir)
                ref_unit, ref_frames = depth_ref[raw_cam]
                expected_u16 = depth_hdf5_to_uint16_mm(ref_frames[which], unit=ref_unit, target_hw=actual_u16.shape)
                if not np.array_equal(actual_u16, expected_u16):
                    max_err = int(np.abs(actual_u16.astype(np.int32) - expected_u16.astype(np.int32)).max())
                    raise ValueError(
                        f"Episode {index} ({path}) {d_key} frame {relative}: lossless uint16 depth mismatch "
                        f"(max_err={max_err} mm)"
                    )


def _verify_depth_video_stream(d_key, raw_cam, video_path, fps, ep_specs):
    """Decode requested timestamps from one FFV1 `.mkv` depth video file and verify bit-exact uint16 mm values."""
    import h5py

    req_keys = []
    timestamps = []
    for index, path, picks, from_ts in ep_specs:
        for relative in picks:
            req_keys.append((index, relative))
            timestamps.append(float(from_ts) + float(relative) / float(fps))
    if not timestamps:
        return
    tol = max(1e-3, 0.55 / float(fps))
    decoded_arr = depth_video.decode_depth_ffv1_mkv(
        video_path,
        timestamps=timestamps,
        tolerance_s=tol,
        fps_hint=float(fps),
    )
    decoded = {rk: decoded_arr[pos] for pos, rk in enumerate(req_keys)}
    for index, path, picks, _ in ep_specs:
        pick_list = [int(i) for i in picks]
        with h5py.File(path, "r") as f:
            ref_frames = depth_video.read_hdf5_depth_uint16(f[f"vision/{raw_cam}/depths"], indices=pick_list)
        for which, relative in enumerate(pick_list):
            actual_u16 = decoded[(index, relative)]
            expected_u16 = depth_hdf5_to_uint16_mm(ref_frames[which], unit="mm", target_hw=actual_u16.shape)
            if not np.array_equal(actual_u16, expected_u16):
                max_err = int(np.abs(actual_u16.astype(np.int32) - expected_u16.astype(np.int32)).max())
                raise ValueError(
                    f"Episode {index} ({path}) {d_key} frame {relative}: lossless uint16 depth mismatch "
                    f"(max_err={max_err} mm)"
                )


def _verify_video_file_job(job):
    """Decode all requested frames from one MP4 (RGB) or MKV (FFV1 depth) file in a single pass."""
    lr_key, raw_cam, video_path, fps, ep_specs, thread_count = job
    if str(lr_key).startswith(DEPTH_FEATURE_PREFIX):
        _verify_depth_video_stream(lr_key, raw_cam, video_path, fps, ep_specs)
        return 0.0

    import h5py
    from XPolicyLab.utils.process_data import decode_image_bit

    targets = []
    for index, path, picks, from_ts in ep_specs:
        for relative in picks:
            targets.append(((index, relative), float(from_ts) + float(relative) / float(fps)))
    decoded = _stream_decode_video_frames(video_path, targets, fps, thread_count=thread_count)
    worst_block = 0.0
    for index, path, picks, _ in ep_specs:
        with h5py.File(path, "r") as f:
            jpegs = [f[f"vision/{raw_cam}/colors"][i] for i in picks]
        for which, relative in enumerate(picks):
            video_rgb = decoded[(index, relative)]
            raw_rgb = decode_image_bit(jpegs[which])
            bdiff = max_block_diff(video_rgb, raw_rgb)
            if bdiff > BLOCK_TOLERANCE:
                msg = f"Episode {index} ({path}) {lr_key} frame {relative}: 16x16 block diff {bdiff:.1f}"
                raise ValueError(f"{msg} > {BLOCK_TOLERANCE}")
            worst_block = max(worst_block, bdiff)
    return worst_block


def _verify_dataset_episodes(dataset, ep_items, depth_map, verify_frames, decode_image_bit):
    """Verify a list of `(index, path, quality, start)` episodes via `dataset[row]`."""
    worst_block = 0.0
    for index, path, quality, start in ep_items:
        n = quality["frames"]
        cam_map = camera_map(quality.get("cameras"))
        picks = _verify_frame_picks(n, verify_frames=verify_frames)
        refs = _read_hdf5_pick_refs(
            path,
            quality,
            picks,
            episode_index=index,
            include_state=True,
            cameras=list(cam_map.values()),
            depth_map=depth_map,
            include_tactile=True,
        )
        state = refs["state"]
        action = refs["action"]
        jpegs = refs["jpegs"]
        depth_ref = refs.get("depth") or {}
        tactile_ref = refs.get("tactile") or {}
        for which, relative in enumerate(picks):
            row = start + relative
            frame = dataset[row]
            assert int(frame["episode_index"]) == index and int(frame["frame_index"]) == relative
            np.testing.assert_allclose(frame["observation.state"].numpy(), state[which], atol=1e-6)
            np.testing.assert_allclose(frame["action"].numpy(), action[which], atol=1e-6)
            for lr_key, expected_rows in tactile_ref.items():
                if lr_key in frame:
                    actual = frame[lr_key].numpy() if hasattr(frame[lr_key], "numpy") else np.asarray(frame[lr_key])
                    expected = np.asarray(expected_rows[which])
                    if actual.dtype != expected.dtype:
                        raise ValueError(
                            f"Episode {index} ({path}) {lr_key} frame {relative}: "
                            f"dtype {actual.dtype} != {expected.dtype}"
                        )
                    np.testing.assert_allclose(actual, expected, atol=1e-6)
            for key, raw_cam in cam_map.items():
                tensor = frame[f"observation.images.{key}"]
                assert tensor.shape[0] == 3, key
                video_rgb = tensor.numpy().transpose(1, 2, 0) * 255.0
                raw_rgb = decode_image_bit(jpegs[raw_cam][which])
                bdiff = max_block_diff(video_rgb, raw_rgb)
                if bdiff > BLOCK_TOLERANCE:
                    msg = f"Episode {index} ({path}) {key} frame {relative}: 16x16 block diff {bdiff:.1f}"
                    raise ValueError(f"{msg} > {BLOCK_TOLERANCE}")
                worst_block = max(worst_block, bdiff)
            for lr_cam, raw_cam in depth_map.items():
                d_key = f"{DEPTH_FEATURE_PREFIX}{lr_cam}"
                if d_key not in frame:
                    raise ValueError(f"Episode {index} ({path}) missing depth frame {d_key}")
                actual_u16 = decode_lerobot_depth_uint16(frame[d_key])
                ref_unit, ref_frames = depth_ref[raw_cam]
                expected_u16 = depth_hdf5_to_uint16_mm(ref_frames[which], unit=ref_unit, target_hw=actual_u16.shape)
                if not np.array_equal(actual_u16, expected_u16):
                    max_err = int(np.abs(actual_u16.astype(np.int32) - expected_u16.astype(np.int32)).max())
                    raise ValueError(
                        f"Episode {index} ({path}) {d_key} frame {relative}: lossless uint16 depth mismatch "
                        f"(max_err={max_err} mm)"
                    )
    return worst_block


def _verify_dataset_batch_job(job):
    """Top-level worker for parallel fallback verification via `LeRobotDataset.__getitem__`."""
    depth_video.install_lerobot_depth_video_patch()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from XPolicyLab.utils.process_data import decode_image_bit

    dataset_dir, name, ep_items, depth_map, verify_frames = job
    dataset = LeRobotDataset(name, root=dataset_dir)
    return _verify_dataset_episodes(dataset, ep_items, depth_map, verify_frames, decode_image_bit)


def _plan_streaming_verify(dataset_dir, dataset, chosen, checked_indices, metas, depth_map, verify_frames):
    """Build `(parquet_jobs, video_jobs)` for fast streaming verification, or return `None` if unsupported."""
    try:
        import av  # noqa: F401
        import pyarrow.parquet as pq
    except ImportError:
        return None
    dataset_dir = Path(dataset_dir)
    data_dir = dataset_dir / "data"
    if not data_dir.is_dir():
        return None
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        return None
    video_tmpl = getattr(dataset.meta, "video_path", None)
    if not isinstance(video_tmpl, str) or not video_tmpl:
        return None

    ds_features = getattr(dataset, "features", None) or {}
    video_depth_map = {
        lr_cam: raw_cam
        for lr_cam, raw_cam in (depth_map or {}).items()
        if (ds_features.get(f"{DEPTH_FEATURE_PREFIX}{lr_cam}") or {}).get("dtype") == "video"
    }
    parquet_depth_map = {
        lr_cam: raw_cam for lr_cam, raw_cam in (depth_map or {}).items() if lr_cam not in video_depth_map
    }

    # Verify legacy PNG depth columns exist in parquet when image-mode depth is present; else fall back.
    if parquet_depth_map:
        first_schema = set(pq.ParquetFile(parquet_files[0]).schema_arrow.names)
        for lr_cam in parquet_depth_map:
            if f"{DEPTH_FEATURE_PREFIX}{lr_cam}" not in first_schema:
                return None

    meta_info = getattr(dataset.meta, "info", None) or {}
    data_tmpl = getattr(dataset.meta, "data_path", None)
    by_parquet = {}
    by_video = {}
    fallback_parquet_eps = []

    for index in checked_indices:
        path, quality = chosen[index]
        meta = metas[index]
        start = int(meta["dataset_from_index"])
        picks = _verify_frame_picks(quality["frames"], verify_frames=verify_frames)
        cam_map = camera_map(quality.get("cameras"))
        for lr_key, raw_cam in cam_map.items():
            c_key = f"videos/observation.images.{lr_key}/chunk_index"
            f_key = f"videos/observation.images.{lr_key}/file_index"
            t_key = f"videos/observation.images.{lr_key}/from_timestamp"
            if c_key not in meta or f_key not in meta or t_key not in meta:
                return None
            if meta[c_key] is None or meta[f_key] is None or meta[t_key] is None:
                raise ValueError(f"Episode {index} ({path}) {lr_key}: null video pointer in meta/episodes")
            vpath = dataset_dir / video_tmpl.format(
                video_key=f"observation.images.{lr_key}",
                chunk_index=int(meta[c_key]),
                file_index=int(meta[f_key]),
            )
            if not vpath.is_file():
                return None
            by_video.setdefault((lr_key, raw_cam, vpath), []).append((index, path, picks, float(meta[t_key])))

        for lr_cam, raw_cam in video_depth_map.items():
            d_key = f"{DEPTH_FEATURE_PREFIX}{lr_cam}"
            c_key = f"videos/{d_key}/chunk_index"
            f_key = f"videos/{d_key}/file_index"
            t_key = f"videos/{d_key}/from_timestamp"
            if c_key not in meta or f_key not in meta or t_key not in meta:
                return None
            if meta[c_key] is None or meta[f_key] is None or meta[t_key] is None:
                raise ValueError(f"Episode {index} ({path}) {d_key}: null depth video pointer in meta/episodes")
            d_rel = depth_video.resolve_lerobot_video_relpath(
                meta_info, d_key, int(meta[c_key]), int(meta[f_key]), root=dataset_dir
            )
            dvpath = dataset_dir / d_rel
            if not dvpath.is_file():
                return None
            by_video.setdefault((d_key, raw_cam, dvpath), []).append((index, path, picks, float(meta[t_key])))

        if isinstance(data_tmpl, str) and "data/chunk_index" in meta and "data/file_index" in meta:
            if meta["data/chunk_index"] is None or meta["data/file_index"] is None:
                raise ValueError(f"Episode {index} ({path}): null data file pointer in meta/episodes")
            ppath = dataset_dir / data_tmpl.format(
                chunk_index=int(meta["data/chunk_index"]),
                file_index=int(meta["data/file_index"]),
            )
            if not ppath.is_file():
                return None
            by_parquet.setdefault(ppath, []).append((index, path, quality, start, picks))
        else:
            fallback_parquet_eps.append((index, path, quality, start, picks))

    if fallback_parquet_eps:
        needed_rows = {start + rel for _, _, _, start, picks in fallback_parquet_eps for rel in picks}
        row_to_parquet = {}
        for ppath in parquet_files:
            pf = pq.ParquetFile(ppath)
            if "index" not in pf.schema_arrow.names:
                return None
            idx_arr = pf.read(columns=["index"]).column("index").to_numpy()
            if len(idx_arr) == 0:
                continue
            lo, hi = int(idx_arr.min()), int(idx_arr.max())
            if not any(lo <= r <= hi for r in needed_rows):
                continue
            for r in idx_arr:
                ri = int(r)
                if ri in needed_rows:
                    row_to_parquet[ri] = ppath
        for ep in fallback_parquet_eps:
            _, _, _, start, picks = ep
            target_files = {row_to_parquet.get(start + rel) for rel in picks}
            if None in target_files or len(target_files) != 1:
                return None
            by_parquet.setdefault(next(iter(target_files)), []).append(ep)

    parquet_jobs = [(dataset_dir, ppath, specs, parquet_depth_map) for ppath, specs in sorted(by_parquet.items())]
    video_jobs = [
        (lr_key, raw_cam, vpath, dataset.fps, sorted(specs, key=lambda s: (s[3], s[0])))
        for (lr_key, raw_cam, vpath), specs in sorted(by_video.items())
    ]
    return parquet_jobs, video_jobs


def _split_video_jobs(raw_video_jobs, desired_workers, *, min_eps_per_split=16):
    """Split large multi-episode MP4 verification jobs across timestamp chunks when workers exceed MP4 count."""
    if desired_workers <= 1 or not raw_video_jobs or len(raw_video_jobs) >= desired_workers:
        return raw_video_jobs
    per_file_splits = max(1, desired_workers // len(raw_video_jobs))
    if per_file_splits <= 1:
        return raw_video_jobs
    out = []
    for lr_key, raw_cam, vpath, fps, specs in raw_video_jobs:
        splits = min(per_file_splits, len(specs) // min_eps_per_split)
        if splits <= 1:
            out.append((lr_key, raw_cam, vpath, fps, specs))
            continue
        for start, end in shard_slices(len(specs), splits):
            if end > start:
                out.append((lr_key, raw_cam, vpath, fps, specs[start:end]))
    return out


def verify(
    dataset_dir,
    name,
    chosen,
    *,
    require_depth=False,
    workers=None,
    verify_sample=None,
    verify_frames=DEFAULT_VERIFY_FRAMES,
    stream_video=True,
):
    depth_video.install_lerobot_depth_video_patch()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from XPolicyLab.utils.process_data import decode_image_bit

    dataset = LeRobotDataset(name, root=dataset_dir)
    frames = sum(q["frames"] for _, q in chosen)
    if (dataset.num_episodes, dataset.num_frames) != (len(chosen), frames):
        raise ValueError(f"Converted {dataset.num_episodes} episodes / {dataset.num_frames} frames, expected {frames}")
    depth_cams = depth_cameras_from_chosen(chosen, require_depth=require_depth)
    depth_map = camera_map(depth_cams) if depth_cams else {}
    depth_encodings = set()
    for lr_cam in depth_map:
        d_key = f"{DEPTH_FEATURE_PREFIX}{lr_cam}"
        feat = dataset.features.get(d_key)
        feat_dtype = feat.get("dtype") if isinstance(feat, dict) else None
        if not feat or feat_dtype not in ("video", "image") or tuple(feat.get("shape") or ())[:1] != (1,):
            raise ValueError(f"Missing or malformed LeRobot depth feature {d_key}: {feat!r}")
        if feat_dtype == "video":
            finfo = feat.get("info") or {}
            if finfo.get("video.codec") and finfo.get("video.codec") != depth_video.DEPTH_CODEC_FFV1:
                raise ValueError(f"Unsupported LeRobot depth video codec for {d_key}: {finfo.get('video.codec')!r}")
            if finfo.get("video.pix_fmt") and finfo.get("video.pix_fmt") != depth_video.DEPTH_PIX_FMT_GRAY16LE:
                raise ValueError(f"Unsupported LeRobot depth video pix_fmt for {d_key}: {finfo.get('video.pix_fmt')!r}")
            depth_encodings.add("ffv1_gray16le_mkv")
        else:
            depth_encodings.add("png_uint16_mm")

    # Always validate metadata for ALL episodes (even when verify_sample samples a subset for frame decoding).
    metas = []
    for index, (path, quality) in enumerate(chosen):
        meta = dataset.meta.episodes[index]
        start, end = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        n = quality["frames"]
        if end - start != n or list(meta["tasks"]) != [quality["instruction"]]:
            raise ValueError(f"Episode {index} ({path}) length or instruction differs")
        metas.append(meta)

    checked_indices = _select_verify_episodes(chosen, verify_sample=verify_sample)
    stream_plan = (
        _plan_streaming_verify(dataset_dir, dataset, chosen, checked_indices, metas, depth_map, verify_frames)
        if stream_video
        else None
    )

    if stream_plan is not None:
        parquet_jobs, raw_video_jobs = stream_plan
        target_workers = (
            max(1, int(workers))
            if workers is not None
            else (1 if (len(parquet_jobs) + len(raw_video_jobs)) < 2 else min(16, _available_cpus()))
        )
        split_video_jobs = _split_video_jobs(raw_video_jobs, target_workers)
        total_jobs = len(parquet_jobs) + len(split_video_jobs)
        pool_workers = _resolve_workers(workers, total_jobs, threshold=2, max_auto=16)
        per_vid_threads = max(1, min(4, _available_cpus() // max(1, pool_workers)))
        video_jobs = [(*job, per_vid_threads) for job in split_video_jobs]

        if pool_workers <= 1:
            for pj in parquet_jobs:
                _verify_parquet_file_job(pj)
            worst_block = max((_verify_video_file_job(vj) for vj in video_jobs), default=0.0)
        else:
            spawn = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(pool_workers, mp_context=spawn) as pool:
                pq_futs = [pool.submit(_verify_parquet_file_job, pj) for pj in parquet_jobs]
                vid_futs = [pool.submit(_verify_video_file_job, vj) for vj in video_jobs]
                for fut in pq_futs:
                    fut.result()
                worst_block = max((fut.result() for fut in vid_futs), default=0.0)
    else:
        ep_items = [
            (idx, chosen[idx][0], chosen[idx][1], int(metas[idx]["dataset_from_index"])) for idx in checked_indices
        ]
        is_real_lerobot = (
            getattr(LeRobotDataset, "__module__", "").startswith("lerobot.") and Path(dataset_dir).is_dir()
        )
        fb_workers = (
            _resolve_workers(workers, len(ep_items), threshold=_VERIFY_PARALLEL_THRESHOLD, max_auto=16)
            if is_real_lerobot
            else 1
        )
        if fb_workers <= 1:
            worst_block = _verify_dataset_episodes(dataset, ep_items, depth_map, verify_frames, decode_image_bit)
        else:
            slices = shard_slices(len(ep_items), fb_workers)
            batch_jobs = [(dataset_dir, name, ep_items[s:e], depth_map, verify_frames) for s, e in slices if e > s]
            spawn = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(len(batch_jobs), mp_context=spawn) as pool:
                worst_block = max(pool.map(_verify_dataset_batch_job, batch_jobs), default=0.0)

    result = dict(
        status="verified",
        episodes=dataset.num_episodes,
        frames=dataset.num_frames,
        fps=dataset.fps,
        max_block_diff=round(worst_block, 2),
    )
    if depth_map:
        result["depth_cameras"] = list(depth_map.keys())
        result["depth_encoding"] = next(iter(depth_encodings)) if len(depth_encodings) == 1 else sorted(depth_encodings)
    if len(checked_indices) < len(chosen):
        result["verify_mode"] = "sampled"
        result["verified_episodes"] = len(checked_indices)
    return result


def _resolve_scratch_dir(scratch_arg):
    """Resolve optional local NVMe scratch directory from CLI `--scratch` or `OFW_EXPORT_SCRATCH`."""
    raw = scratch_arg if scratch_arg is not None else os.environ.get("OFW_EXPORT_SCRATCH")
    if not raw:
        return None
    return Path(raw).resolve()


def _publish_from_scratch(src_dir, dst_dir):
    """Move or copy a completed dataset from local NVMe scratch into `dst_dir` without leaving partial state."""
    src_dir = Path(src_dir).resolve()
    dst_dir = Path(dst_dir).resolve()
    if src_dir == dst_dir:
        return
    if dst_dir.exists():
        raise FileExistsError(f"Destination dataset directory already exists: {dst_dir}")
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src_dir, dst_dir)
        return
    except OSError:
        pass
    tmp_dst = Path(tempfile.mkdtemp(prefix=f".{dst_dir.name}.tmp.", dir=dst_dir.parent))
    try:
        shutil.copytree(src_dir, tmp_dst, dirs_exist_ok=True)
        os.rename(tmp_dst, dst_dir)
    except BaseException:
        shutil.rmtree(tmp_dst, ignore_errors=True)
        raise
    shutil.rmtree(src_dir, ignore_errors=True)


def _write_dataset_metadata(dataset_dir, name, config, chosen, verification):
    (dataset_dir / "collection_config.json").write_text(json.dumps(config, indent=2) + "\n")
    provenance = [dict(raw=str(Path(path).resolve()), **quality) for path, quality in chosen]
    (dataset_dir / "collection_quality.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (dataset_dir / "export_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (dataset_dir / "README.md").write_text(card(name, config, chosen, verification))


def merge_shards(
    shard_dirs,
    name,
    output,
    *,
    require_depth=True,
    workers=None,
    verify_sample=None,
    verify_frames=DEFAULT_VERIFY_FRAMES,
    stream_video=True,
    scratch=None,
    skip_verify=False,
):
    """Join pre-exported unit/shard LeRobot v3 datasets via `aggregate_datasets` without re-encoding video or PNG."""
    shard_paths = [Path(p).resolve() for p in shard_dirs]
    if not shard_paths:
        raise ValueError("merge_shards requires at least one shard directory")
    output = Path(output).resolve()
    dataset_dir = output / name
    if dataset_dir.exists():
        raise FileExistsError(f"Output dataset directory already exists: {dataset_dir}")

    configs = []
    chosen = []
    seen_layouts = set()
    shard_verifications = []
    for sp in shard_paths:
        if not sp.is_dir():
            raise FileNotFoundError(f"Missing shard directory: {sp}")
        cfg_path = sp / "collection_config.json"
        qual_path = sp / "collection_quality.json"
        if not cfg_path.is_file() or not qual_path.is_file():
            raise FileNotFoundError(f"Shard {sp} is missing collection_config.json or collection_quality.json")
        configs.append(json.loads(cfg_path.read_text()))
        ver_path = sp / "export_verification.json"
        shard_verifications.append(json.loads(ver_path.read_text()) if ver_path.is_file() else None)
        for entry in json.loads(qual_path.read_text()):
            q = dict(entry)
            raw_path = Path(q.pop("raw"))
            key = (q["env_cfg"], layout_key(q))
            if key in seen_layouts:
                raise ValueError(f"Duplicate layout across merged shards: {raw_path} ({q['env_cfg']})")
            seen_layouts.add(key)
            chosen.append((raw_path, q))

    if not chosen:
        raise ValueError("No episodes found across merged shards")
    if len({json.dumps(c.get("revision")) for c in configs}) > 1:
        raise ValueError("Merged shards were collected with different code revisions")
    _check_chosen_consistency(chosen)
    depth_cameras_from_chosen(chosen, require_depth=require_depth)

    config = configs[0] if len(configs) == 1 else dict(revision=configs[0].get("revision"), runs=configs)
    scratch_path = Path(scratch).resolve() if scratch is not None else None
    use_scratch = scratch_path is not None and scratch_path != output
    build_root = scratch_path if use_scratch else output
    build_dir = build_root / name
    if build_dir.exists():
        raise FileExistsError(f"Build directory already exists: {build_dir}")
    build_root.mkdir(parents=True, exist_ok=True)

    depth_video.install_lerobot_depth_video_patch()
    from lerobot.datasets.aggregate import aggregate_datasets

    raw_repo_ids = [sp.name for sp in shard_paths]
    if len(set(raw_repo_ids)) != len(raw_repo_ids):
        repo_ids = [f"{sp.name}_shard{i:03d}" for i, sp in enumerate(shard_paths)]
    else:
        repo_ids = raw_repo_ids
    aggregate_datasets(repo_ids, name, roots=shard_paths, aggr_root=build_dir)

    if skip_verify:
        verification = dict(
            status="skipped",
            episodes=len(chosen),
            frames=sum(int(q["frames"]) for _, q in chosen),
            fps=chosen[0][1]["fps"],
            shards_merged=len(shard_paths),
            all_shards_verified=all(isinstance(v, dict) and v.get("status") == "verified" for v in shard_verifications),
        )
    else:
        verification = verify(
            build_dir,
            name,
            chosen,
            require_depth=require_depth,
            workers=workers,
            verify_sample=verify_sample,
            verify_frames=verify_frames,
            stream_video=stream_video,
        )
    _write_dataset_metadata(build_dir, name, config, chosen, verification)
    if use_scratch:
        _publish_from_scratch(build_dir, dataset_dir)
    return verification


def expert_line(expert):
    if not expert:
        return "no registered version (collected before scripts/datagen/experts.json)"
    line = f"`{expert['task']}` {expert['version']} (scripts/datagen/experts.json, code of {expert['commit'][:9]})"
    return line + (f"; these files differed from it: {', '.join(expert['drift'])}" if expert["drift"] else "")


def card(name, config, chosen, verification):
    q = chosen[0][1]
    revision = config.get("revision") or {}
    scenes = {}
    for _, c in chosen:
        scenes.setdefault((c["env_cfg"], c["config_name"]), set()).add(c["layout_seed"])
    envs = "; ".join(f"`{e}` ({sum(c['env_cfg'] == e for _, c in chosen)} episodes)" for e, _ in scenes)
    layouts = "; ".join(f"seed folders {sorted(s)} of `Eval_Layout/RoboDojo/{n}`" for (_, n), s in scenes.items())
    instructions = sorted({c["instruction"] for _, c in chosen})
    instruction = (
        f'"{q["instruction"]}"'
        if len(instructions) == 1
        else f'{len(instructions)} distinct, e.g. "{q["instruction"]}"'
    )
    cam_map = camera_map(q.get("cameras"))
    cam_desc = ", ".join(f"`observation.images.{k}` (`{raw}`)" for k, raw in cam_map.items())
    state_keys = q.get("state_keys") or list(STANDARD_STATE_KEYS)
    is_sharpa = str(q.get("robot_model") or "").startswith("g1d_sharpa_wave") or any(
        len(v) == 22 for v in (q.get("hand_joint_names") or {}).values()
    )
    is_wuji21 = str(q.get("robot_model") or "").startswith("g1d_wuji_hand2_") or (
        q.get("robot_model") is None and any(len(v) == 20 for v in (q.get("hand_joint_names") or {}).values())
    )
    if state_keys == list(STANDARD_STATE_KEYS) and not q.get("hand_joint_names") and not is_sharpa and not is_wuji21:
        robot_label = "Unitree G1-D (Dex1-1 grippers)"
        state_desc = (
            "`observation.state`, `action` (16): left arm joints 1-7 (rad), left gripper, right arm joints 1-7, right"
            " gripper\n"
            "  (converter motor names `left_joint_0..7`, `right_joint_0..7`). Gripper state is the measured finger"
            " opening and the\n"
            "  gripper action the command, both 0 = closed .. 1 = open; arm actions are joint position targets."
        )
    elif is_wb19_state_keys(state_keys) and not q.get("hand_joint_names") and not is_sharpa and not is_wuji21:
        robot_label = "Unitree G1-D (Dex1-1 grippers)"
        state_desc = (
            "`observation.state`, `action` (19, `g1d_wb19`): left arm joints 1-7 (rad), left gripper, right arm "
            "joints 1-7, right gripper, waist `[yaw, pitch]` (rad), lift height (m, 0..0.42) (converter motor names "
            "`left_joint_0..7`, `right_joint_0..7`, `waist_yaw`, `waist_pitch`, `lift_height`). Gripper state is the "
            "measured finger opening and the gripper action the command, both 0 = closed .. 1 = open; arm and body "
            "actions are joint position targets (fixed base, no `base_velocity`)."
        )
    elif is_sharpa:
        s_motors = state_motor_names(q)
        a_motors = action_motor_names(q)
        extra_keys = [k for k in state_keys if k not in STANDARD_STATE_KEYS]
        robot_label = (
            "Unitree G1-D (Sharpa Wave W01 SE 22-DoF hands)"
            if str(q.get("robot_model") or "") == "g1d_sharpa_wave_w01_se"
            else "Unitree G1-D (Sharpa Wave 22-DoF hands)"
        )
        extra_desc = f" plus `{', '.join(extra_keys)}` ({', '.join(s_motors[58:])})" if extra_keys else ""
        if len(s_motors) != len(a_motors):
            state_desc = (
                f"`observation.state` ({len(s_motors)}) / `action` ({len(a_motors)}): `[L7, L22, R7, R22]` (rad)"
                f"{extra_desc}; action excludes state-only `base_pose` (`{', '.join(a_motors[58:])}`)."
            )
        else:
            state_desc = (
                f"`observation.state`, `action` ({len(s_motors)}): `[L7, L22, R7, R22]` (rad){extra_desc}; "
                f"converter motor names `left_joint_0..28`, `right_joint_0..28`"
                + (f", `{', '.join(s_motors[58:])}`." if extra_keys else ".")
            )
    elif is_wuji21:
        motors = state_motor_names(q)
        extra_keys = [k for k in state_keys if k not in STANDARD_STATE_KEYS]
        robot_label = "Unitree G1-D (Wuji Hand 2.1 20-DoF hands)"
        extra_desc = f" plus `{', '.join(extra_keys)}` ({', '.join(motors[54:])})" if extra_keys else ""
        state_desc = (
            f"`observation.state`, `action` ({len(motors)}): `[L7, L20, R7, R20]` (rad){extra_desc}; "
            f"converter motor names `left_joint_0..26`, `right_joint_0..26`"
            + (f", `{', '.join(motors[54:])}`." if extra_keys else ".")
        )
    else:
        robot_label = "Unitree G1-D"
        state_desc = f"`observation.state`, `action`: concatenated `{', '.join(state_keys)}`."
    depth_line = ""
    if q.get("depth"):
        d = q["depth"]
        d_map = camera_map(d.get("cameras") or ())
        depth_desc = ", ".join(f"`{DEPTH_FEATURE_PREFIX}{k}` (`{raw}`)" for k, raw in d_map.items())
        depth_line = (
            f"- Depth: {depth_desc} (lossless 16-bit FFV1 `gray16le` `.mkv` video, `uint16` mm, "
            f"`0` = invalid/out-of-range; raw HDF5 `vision/<cam>/depths` in lossless FFV1 `gray16le` `.mkv` "
            f"or legacy `uint16` mm / `float32` m).\n"
        )
    aff2d_line = ""
    if q.get("affordance_2d"):
        a2 = q["affordance_2d"]
        cams = ", ".join(f"`{c}`" for c in (a2.get("cameras") or ()))
        hw = f"{a2['heatmap_hw'][0]}x{a2['heatmap_hw'][1]}"
        aff2d_line = (
            f"- 2D affordance annotations (stored in raw HDF5 `affordance_2d/`): cameras {cams}, "
            f"normalized object/affordance BBoxes, top-{a2.get('top_k', 16)} 2D grasp keypoints, "
            f"and compact `uint8` heatmaps ({hw}).\n"
        )
    grasp_counts = {}
    for _, c in chosen:
        if c.get("grasp_type"):
            grasp_counts[c["grasp_type"]] = grasp_counts.get(c["grasp_type"], 0) + 1
    grasp_line = (
        f"- Grasp types: {', '.join(f'`{k}` ({v})' for k, v in sorted(grasp_counts.items()))}.\n"
        if grasp_counts
        else ""
    )
    tactile_line = ""
    if q.get("tactile"):
        parts = []
        if "physx_elastomer_force" in q["tactile"]:
            pf = q["tactile"]["physx_elastomer_force"]
            parts.append(f"PhysX elastomer contact forces ({pf['channels']} ch, N)")
        if "official_tacmap_depth" in q["tactile"]:
            tm = q["tactile"]["official_tacmap_depth"]
            units = "/".join(sorted((tm.get("units") or {}).values()))
            hw = f"{tm['shape_hw'][0]}x{tm['shape_hw'][1]}"
            parts.append(f"`official_tacmap_depth` ({tm['channels']} ch, {hw}, {units})")
        if parts:
            tactile_line = (
                f"- Tactile (stored independently in raw HDF5 `tactile/`; depth is never converted to N): "
                f"{'; '.join(parts)}.\n"
            )
    return f"""# {name}

{robot_label} `{q["task"]}` demonstrations generated in simulation by OpenFlywheel's scripted expert
(`scripts/datagen`), converted with XPolicyLab's official LeRobot v3.0 converter.

- Episodes / frames / fps: {verification["episodes"]} / {verification["frames"]} / {verification["fps"]}
- Instruction: {instruction}
- Simulation: env config {envs}, physics step {q["physics_dt"]:.6f} s. Evaluate policies trained on this data with
  the same `--env-cfg`.
- Acceptance: `{q["acceptance_version"]}` (`{q["plugin"]}`), held for {q["hold_frames"]} frames.
- Expert: {expert_line(q.get("expert"))}.
{grasp_line}- Layouts: {layouts}, marked as training layouts; do not evaluate on them.
- Code: {revision.get("commit", "unknown")} (uncommitted changes: {revision.get("dirty", "unknown")}).

## Features

- {state_desc}
- {cam_desc}: 640 x 480 RGB video.
{depth_line}{aff2d_line}{tactile_line}
The full data contract, including the mapping to the real robot, is `scripts/datagen/CONTRACT.md` in OpenFlywheel.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, action="append", help="run_batch.py output (raw/, collection_config.json)")
    parser.add_argument(
        "--merge-shard",
        type=Path,
        action="append",
        help="pre-exported unit/shard LeRobot v3 dataset dir to join via aggregate_datasets without re-encoding",
    )
    parser.add_argument("--episodes", type=int, help="number of accepted distinct-layout episodes to export")
    parser.add_argument("--name", required=True, help="dataset name (LeRobot repo id)")
    parser.add_argument("--output", type=Path, help="default <first run>/lerobot; the dataset goes to <output>/<name>")
    parser.add_argument(
        "--scratch",
        type=Path,
        default=None,
        help="local NVMe scratch dir for staging, shard outputs, and verification before publishing to --output "
        "(env: OFW_EXPORT_SCRATCH)",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="explicit writable directory for HDF5 staging symlinks (default: <scratch>/_staging_<name>, "
        "ROOT/data if writable, $OFW_JOB_DIR, $TMPDIR, or <output>/.staging_<name>)",
    )
    parser.add_argument("--shards", type=int, default=1, help="slices converted separately, then joined")
    parser.add_argument("--workers", type=int, help="converters at a time (default --shards; each AV1-encodes)")
    parser.add_argument(
        "--vcodec",
        choices=SUPPORTED_VCODECS,
        default=DEFAULT_VCODEC,
        help="video encoder (default libsvtav1; av1_nvenc / h264_nvenc require NVENC GPU host)",
    )
    parser.add_argument(
        "--av1-preset", type=int, default=DEFAULT_AV1_PRESET, help="SVT-AV1 preset (default 8; avoids preset 12 blocks)"
    )
    parser.add_argument(
        "--av1-threads",
        type=int,
        default=None,
        help="SVT-AV1 logical processor cap (`lp`) per camera encoder "
        "(default: auto from CPUs/(workers*cams); 0=uncapped)",
    )
    parser.add_argument(
        "--depth-png-compress-level",
        type=int,
        default=DEFAULT_DEPTH_PNG_COMPRESS_LEVEL,
        help="lossless zlib compression level (0-9) for 16-bit depth PNGs "
        "(default 1; ~4x faster than Pillow default 6)",
    )
    parser.add_argument(
        "--check-workers",
        type=int,
        default=None,
        help="worker processes for check_raw_episodes (default: auto when >=8 episodes)",
    )
    parser.add_argument(
        "--verify-workers",
        type=int,
        default=None,
        help="worker processes for post-export verification (default: auto)",
    )
    parser.add_argument(
        "--verify-sample",
        type=int,
        default=None,
        help="verify frame pixels/state/depth on a deterministic stratified sample of N episodes (metadata checked on "
        "all episodes; default: verify all episodes)",
    )
    parser.add_argument(
        "--verify-frames",
        type=int,
        default=DEFAULT_VERIFY_FRAMES,
        help="sampled frames checked per verified episode (default 5)",
    )
    parser.add_argument(
        "--no-stream-verify",
        action="store_true",
        help="disable streaming Parquet+PyAV verification and fall back to LeRobotDataset.__getitem__",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip frame verification (for unit-level pre-sharding before --merge-shard; writes status='skipped' so "
        "audit.py blocks accidental release)",
    )
    parser.add_argument(
        "--filter-twitch",
        action="store_true",
        help="skip episodes exhibiting high-frequency arm twitching or physics-bounce spikes",
    )
    twitch.add_twitch_args(parser)
    parser.add_argument(
        "--filter-imaging",
        action="store_true",
        help="skip episodes exhibiting severe overexposure, underexposure, dynamic-range collapse, or blur",
    )
    imaging_quality.add_imaging_args(parser)
    parser.add_argument(
        "--allow-no-depth",
        action="store_true",
        help="allow exporting legacy RGB-only HDF5 runs without vision/<cam>/depths (new runs require depth)",
    )
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be >= 1")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.av1_threads is not None and args.av1_threads < 0:
        parser.error("--av1-threads must be >= 0")
    if not 0 <= args.depth_png_compress_level <= 9:
        parser.error("--depth-png-compress-level must be in 0..9")
    if args.verify_frames < 1:
        parser.error("--verify-frames must be >= 1")
    if args.verify_sample is not None and args.verify_sample < 1:
        parser.error("--verify-sample must be >= 1")
    require_depth = not args.allow_no_depth
    scratch = _resolve_scratch_dir(args.scratch)

    if args.merge_shard:
        if args.run:
            parser.error("--merge-shard and --run are mutually exclusive")
        if args.output is None:
            parser.error("--output is required when using --merge-shard")
        output = args.output.resolve()
        dataset_dir = output / args.name
        verification = merge_shards(
            args.merge_shard,
            args.name,
            output,
            require_depth=require_depth,
            workers=args.verify_workers,
            verify_sample=args.verify_sample,
            verify_frames=args.verify_frames,
            stream_video=not args.no_stream_verify,
            scratch=scratch,
            skip_verify=args.skip_verify,
        )
        print(
            f"Merged {len(args.merge_shard)} shards ({verification['status']}: "
            f"{verification['episodes']} episodes / {verification['frames']} frames): {dataset_dir}"
        )
        return

    if not args.run or args.episodes is None:
        parser.error("--run and --episodes are required unless using --merge-shard")
    output = (args.output or args.run[0] / "lerobot").resolve()
    dataset_dir = output / args.name
    use_scratch = scratch is not None and scratch != output
    build_root = scratch if use_scratch else output
    build_dir = build_root / args.name
    staging_root, ephemeral_staging = _resolve_staging_root(
        args.name,
        build_root,
        scratch=scratch if use_scratch else None,
        staging_dir=args.staging_dir,
    )
    staging = staging_root / args.name
    stale_staging = staging_root.exists() if ephemeral_staging else staging.exists()
    if not stale_staging and not ephemeral_staging and args.shards > 1:
        stale_staging = any((staging_root / f"{args.name}_shard{k:03d}").exists() for k in range(args.shards))
    if args.episodes < 0 or dataset_dir.exists() or build_dir.exists() or stale_staging:
        parser.error(f"--episodes must be >= 0 (0 = all) and {dataset_dir}, {build_dir}, {staging} must not exist")
    configs = [json.loads((run / "collection_config.json").read_text()) for run in args.run]
    if len({json.dumps(c.get("revision")) for c in configs}) > 1:
        parser.error("the runs were collected with different code revisions")
    config = configs[0] if len(configs) == 1 else dict(revision=configs[0].get("revision"), runs=configs)
    chosen = select(
        [run / "raw" for run in args.run],
        args.episodes,
        filter_twitch=args.filter_twitch,
        window_s=args.window_s,
        rev_speed=args.rev_speed,
        max_rev_burst=args.max_rev_burst,
        max_state_speed=args.max_state_speed,
        max_track_err=args.max_track_err,
        filter_imaging=args.filter_imaging,
        imaging_preset=args.imaging_preset,
        imaging_cameras=args.imaging_cameras,
        imaging_frames_per_episode=args.imaging_frames_per_episode,
        imaging_camera_mode=args.imaging_camera_mode,
        max_white_clip=args.max_white_clip,
        max_luma_mean=args.max_luma_mean,
        dimmed_min_p99=args.dimmed_min_p99,
        dimmed_min_ceil_clip=args.dimmed_min_ceil_clip,
        dimmed_max_luma_std=args.dimmed_max_luma_std,
        dimmed_max_sobel=args.dimmed_max_sobel,
        max_black_clip=args.max_black_clip,
        min_luma_mean=args.min_luma_mean,
        min_dynamic_range=args.min_dynamic_range,
        min_luma_std=args.min_luma_std,
        min_sharpness=args.min_sharpness,
        min_sharpness_norm=args.min_sharpness_norm,
        min_bad_frame_ratio=args.min_bad_frame_ratio,
        wrist_safe=args.wrist_safe,
    )
    _check_vcodec_available(args.vcodec)
    check_raw_episodes(chosen, require_depth=require_depth, workers=args.check_workers)
    task = chosen[0][1]["task"]
    cameras = chosen[0][1].get("cameras")
    depth_cameras = depth_cameras_from_chosen(chosen, require_depth=require_depth)
    state_keys = chosen[0][1].get("state_keys")
    action_keys = chosen[0][1].get("action_keys")
    wb19 = is_wb19_state_keys(state_keys)
    build_root.mkdir(parents=True, exist_ok=True)
    if args.shards == 1:
        try:
            stage(staging, task, chosen)
            convert(
                f"{args.name}.{task}.*",
                args.name,
                args.episodes,
                build_root,
                av1_preset=args.av1_preset,
                cameras=cameras,
                state_keys=state_keys,
                action_keys=action_keys,
                wb19=wb19,
                depth_cameras=depth_cameras or None,
                av1_threads=args.av1_threads,
                vcodec=args.vcodec,
                depth_png_compress_level=args.depth_png_compress_level,
                staging_root=staging_root,
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if ephemeral_staging:
                shutil.rmtree(staging_root, ignore_errors=True)
    else:
        try:
            convert_shards(
                args.name,
                task,
                chosen,
                build_root,
                args.shards,
                args.workers or args.shards,
                av1_preset=args.av1_preset,
                wb19=wb19,
                depth_cameras=depth_cameras or None,
                av1_threads=args.av1_threads,
                vcodec=args.vcodec,
                depth_png_compress_level=args.depth_png_compress_level,
                scratch=scratch if use_scratch else None,
                staging_root=staging_root,
            )
        finally:
            if ephemeral_staging:
                shutil.rmtree(staging_root, ignore_errors=True)
    if args.skip_verify:
        verification = dict(
            status="skipped",
            episodes=len(chosen),
            frames=sum(int(q["frames"]) for _, q in chosen),
            fps=chosen[0][1]["fps"],
        )
    else:
        verification = verify(
            build_dir,
            args.name,
            chosen,
            require_depth=require_depth,
            workers=args.verify_workers,
            verify_sample=args.verify_sample,
            verify_frames=args.verify_frames,
            stream_video=not args.no_stream_verify,
        )
    _write_dataset_metadata(build_dir, args.name, config, chosen, verification)
    if use_scratch:
        _publish_from_scratch(build_dir, dataset_dir)
    if verification["status"] == "verified":
        print(f"Verified {verification['episodes']} episodes / {verification['frames']} frames: {dataset_dir}")
    else:
        print(
            f"Exported (verification {verification['status']}) {verification['episodes']} episodes / "
            f"{verification['frames']} frames: {dataset_dir}"
        )


if __name__ == "__main__":
    main()
