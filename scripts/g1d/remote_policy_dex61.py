#!/usr/bin/env python3
"""Evaluate a 61-D head-stereo G1-D Sharpa Wave policy over openpi-style msgpack WebSocket.

Pairs with `scripts/g1d/serve_ewam_g1d_dex61.py` for stereo 61-D dexterous-hand beverage evaluation
(Pick and Place tasks on round lounge tables):

  - State / Action (61-D):
      [0:7]   left_arm_joint_state   (7D rad)
      [7:29]  left_ee_joint_state    (22D Sharpa Wave rad)
      [29:36] right_arm_joint_state  (7D rad)
      [36:58] right_ee_joint_state   (22D Sharpa Wave rad)
      [58:60] waist_joint_state      (2D [waist_yaw, waist_pitch] rad)
      [60:61] lift_joint_state       (1D [lift_height] m)
  - Cameras: head stereo (`cam_head` -> `observation/images/head_left`,
    `cam_head_right` -> `observation/images/head_right`).
  - Critical initialization order: invokes `plugin.Episode(env)` BEFORE frame 0 `env.get_obs()`,
    ensuring Task 5 Place establishes its standing-hold initialization before the first observation.
  - Locks wheeled AGV base (`base_velocity = [0.0, 0.0]`) when `body_rb.mobile` is True.
  - Audits every episode via the plugin's policy-agnostic `plugin.audit(priv, quality)` and writes
    `episode_<id:06d>.json` for downstream benchmark scoring,
    plus `episode_<id:06d>.npz` action/state trace and optional side-by-side stereo MP4 (`--save-video`).

Usage (Isaac env, repo root; policy server already listening):
    PYTHONPATH=.:XPolicyLab python scripts/g1d/remote_policy_dex61.py \\
        --task g1d_pick_beverage_row --plugin g1d_pick_beverage_row_sharpa \\
        --env-cfg g1d_sharpa_wave_w01_se \\
        --seed 9500 --layout-ids 0 \\
        --output /shared/tmp/$USER/ewam-dex61-eval/smoke/pick \\
        --server ws://127.0.0.1:8001 --device cuda:0 --device_id 0
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENV_KEY = "OFW_REMOTE_POLICY_DEX61"  # JSON config surviving main.py's os.execv restarts
STATE_DIM = 61
ACTION_DIM = 61

SLICE_LEFT_ARM = slice(0, 7)
SLICE_LEFT_HAND = slice(7, 29)
SLICE_RIGHT_ARM = slice(29, 36)
SLICE_RIGHT_HAND = slice(36, 58)
SLICE_WAIST = slice(58, 60)
SLICE_LIFT = slice(60, 61)

STATE_SPEC: tuple[tuple[str, int, slice], ...] = (
    ("left_arm_joint_state", 7, SLICE_LEFT_ARM),
    ("left_ee_joint_state", 22, SLICE_LEFT_HAND),
    ("right_arm_joint_state", 7, SLICE_RIGHT_ARM),
    ("right_ee_joint_state", 22, SLICE_RIGHT_HAND),
    ("waist_joint_state", 2, SLICE_WAIST),
    ("lift_joint_state", 1, SLICE_LIFT),
)

STEREO_CAMERAS: dict[str, str] = {
    "cam_head": "head_left",
    "cam_head_right": "head_right",
}


def codec():
    """OpenPI-compatible msgpack_numpy pack/unpack functions."""
    import msgpack

    def pack(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {
                b"__ndarray__": True,
                b"data": arr.tobytes(),
                b"dtype": arr.dtype.str,
                b"shape": arr.shape,
            }
        if isinstance(obj, np.generic):
            return {
                b"__npgeneric__": True,
                b"data": obj.item(),
                b"dtype": obj.dtype.str,
            }
        return obj

    def unpack(obj: Any) -> Any:
        if isinstance(obj, dict):
            if b"__ndarray__" in obj:
                return np.ndarray(
                    buffer=obj[b"data"],
                    dtype=np.dtype(obj[b"dtype"]),
                    shape=tuple(obj[b"shape"]),
                ).copy()
            if "__ndarray__" in obj:
                return np.ndarray(
                    buffer=obj["data"],
                    dtype=np.dtype(obj["dtype"]),
                    shape=tuple(obj["shape"]),
                ).copy()
            if b"__npgeneric__" in obj:
                return np.dtype(obj[b"dtype"]).type(obj[b"data"])
            if "__npgeneric__" in obj:
                return np.dtype(obj["dtype"]).type(obj["data"])
        return obj

    return (
        lambda o: msgpack.packb(o, default=pack),
        lambda b: msgpack.unpackb(b, object_hook=unpack),
    )


def pack_state61(obs: dict[str, Any]) -> np.ndarray:
    """Pack `obs['state']` into the 61-D float32 EWAM vector `[L7, L22, R7, R22, waist2, lift1]`."""
    state_map = obs.get("state")
    if not isinstance(state_map, dict):
        raise KeyError("Observation missing 'state' dict")
    parts: list[np.ndarray] = []
    for key, dim, _ in STATE_SPEC:
        if key not in state_map:
            raise KeyError(f"obs['state'] missing required 61-D key {key!r}; present={sorted(state_map)}")
        arr = np.asarray(state_map[key], dtype=np.float32).reshape(-1)
        if arr.shape != (dim,):
            raise ValueError(f"obs['state'][{key!r}] expected shape ({dim},), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"obs['state'][{key!r}] contains non-finite values")
        parts.append(arr)
    vec = np.concatenate(parts, axis=0).astype(np.float32)
    assert vec.shape == (STATE_DIM,)
    return vec


def extract_hand_limits(env: Any) -> dict[str, np.ndarray]:
    """Read `(22, 2)` `[lower, upper]` rad joint limits per side from target dexhand robots."""
    limits: dict[str, np.ndarray] = {}
    rm = getattr(env, "robot_manager", None)
    for rb in getattr(rm, "robot_list", ()) or ():
        if getattr(rb, "type", None) != "target":
            continue
        fn = getattr(rb, "hand_limits", None)
        if not callable(fn):
            continue
        lim = np.asarray(fn(), dtype=np.float64)
        if lim.ndim == 2 and lim.shape[1] == 2:
            arm_name = str(getattr(rb, "arm_name", "")).lower()
            side = "left" if arm_name.startswith("left") else "right" if arm_name.startswith("right") else None
            if side is not None:
                limits[side] = lim
    return limits


def clamp_action61(
    row61: np.ndarray,
    hand_limits: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, int]:
    """Validate a 61-D action vector and clamp 22-D hand targets into URDF `[lower, upper]` bounds.

    Returns `(clamped_row61_float64, clipped_hand_sides_count)` so traces, smoothing blends, and
    action stats reflect the exact targets sent to Isaac Sim.
    """
    arr = np.asarray(row61, dtype=np.float64).reshape(-1).copy()
    if arr.shape != (ACTION_DIM,):
        raise ValueError(f"Expected 61-D action row, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Predicted 61-D action contains NaN or Inf")
    clips = 0
    if hand_limits:
        if "left" in hand_limits:
            lim = hand_limits["left"]
            clamped = np.clip(arr[SLICE_LEFT_HAND], lim[:, 0], lim[:, 1])
            if not np.allclose(clamped, arr[SLICE_LEFT_HAND]):
                clips += 1
            arr[SLICE_LEFT_HAND] = clamped
        if "right" in hand_limits:
            lim = hand_limits["right"]
            clamped = np.clip(arr[SLICE_RIGHT_HAND], lim[:, 0], lim[:, 1])
            if not np.allclose(clamped, arr[SLICE_RIGHT_HAND]):
                clips += 1
            arr[SLICE_RIGHT_HAND] = clamped
    return arr, clips


def unpack_action61(
    row61: np.ndarray,
    *,
    mobile_base: bool = False,
    hand_limits: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Unpack one 61-D action vector into `env.take_action(...)` command dict.

    When `hand_limits` (`{"left": (22, 2), "right": (22, 2)}`) is provided, hand commands are
    clamped into `[lower, upper]` so flow-matching predictions slightly beyond URDF bounds satisfy
    `DexHandTargets.validate_hand_position`.
    """
    arr, _ = clamp_action61(row61, hand_limits=hand_limits)
    action: dict[str, Any] = {
        "left_arm_joint_state": np.asarray(arr[SLICE_LEFT_ARM], dtype=np.float64),
        "left_ee_joint_state": np.asarray(arr[SLICE_LEFT_HAND], dtype=np.float64),
        "right_arm_joint_state": np.asarray(arr[SLICE_RIGHT_ARM], dtype=np.float64),
        "right_ee_joint_state": np.asarray(arr[SLICE_RIGHT_HAND], dtype=np.float64),
        "waist_joint_state": [float(arr[58]), float(arr[59])],
        "lift_joint_state": [float(arr[60])],
    }
    if mobile_base:
        action["base_velocity"] = [0.0, 0.0]
    return action


def has_mobile_base(env: Any) -> bool:
    """Return True if the target robot exposes a wheeled mobile base that must be zero-velocity locked."""
    rm = getattr(env, "robot_manager", None)
    for rb in getattr(rm, "robot_list", ()) or ():
        if getattr(rb, "type", None) == "target" and hasattr(rb, "body_dims"):
            return bool(getattr(rb, "mobile", False))
    return False


def build_request(obs: dict[str, Any], prompt: str | None = None, *, seed: int | None = None) -> dict[str, Any]:
    """Build openpi msgpack request containing 61-D state, stereo RGB frames, and prompt."""
    vision = obs.get("vision")
    if not isinstance(vision, dict):
        raise KeyError("Observation missing 'vision' dict")
    msg: dict[str, Any] = {"observation/state": pack_state61(obs)}
    if prompt is not None:
        msg["prompt"] = str(prompt)
    if seed is not None:
        msg["seed"] = int(seed)
    for raw_cam, wire_name in STEREO_CAMERAS.items():
        cam_entry = vision.get(raw_cam)
        if not isinstance(cam_entry, dict) or "color" not in cam_entry:
            raise KeyError(f"obs['vision'] missing stereo camera {raw_cam!r}['color']; present={sorted(vision)}")
        color = np.asarray(cam_entry["color"], dtype=np.uint8)
        if color.ndim == 3 and color.shape[-1] == 4:
            color = color[..., :3]
        msg[f"observation/images/{wire_name}"] = np.ascontiguousarray(color, dtype=np.uint8)
    return msg


def smooth_chunk61(chunk: np.ndarray, last: np.ndarray | None, sigma: float, blend: int) -> np.ndarray:
    """Optional Gaussian low-pass over chunk and linear boundary blend from previous 61-D command."""
    out = np.asarray(chunk, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected chunk [T, 61], got {out.shape}")
    if sigma > 0.0 and len(out) > 1:
        from scipy.ndimage import gaussian_filter1d

        out = gaussian_filter1d(out, float(sigma), axis=0, mode="nearest")
    if blend > 0 and last is not None and len(out) > 0:
        n = min(int(blend), len(out))
        w = (1.0 - np.arange(1, n + 1, dtype=np.float64) / (int(blend) + 1.0))[:, None]
        out[:n] = w * np.asarray(last, dtype=np.float64)[None, :] + (1.0 - w) * out[:n]
    return out


def episode_prompt(
    env: Any,
    obs: dict[str, Any],
    plugin: Any,
    prompts: dict[str, str] | None,
    layout_id: int,
) -> tuple[str | None, str | None]:
    """Resolve episode prompt from `--prompts`, else layout JSON `Instruction`, else `obs['instruction']`."""
    if prompts and str(layout_id) in prompts and prompts[str(layout_id)] is not None:
        return str(prompts[str(layout_id)]), "prompts"
    layouts = getattr(getattr(getattr(env, "scene_manager", None), "layout_manager", None), "saved_layouts", None)
    layout = (layouts or [None])[0] or {}
    if isinstance(layout.get("Instruction"), str) and layout["Instruction"].strip():
        return layout["Instruction"].strip(), "layout"
    if obs.get("instruction"):
        return str(obs["instruction"]).strip(), "env"
    if plugin is not None and getattr(plugin, "INSTRUCTION", None):
        return str(plugin.INSTRUCTION), "plugin"
    return None, None


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _write_stereo_video(path: Path, frames_sbs: list[np.ndarray], fps: int = 30) -> bool:
    """Write side-by-side stereo RGB frames `[H, 2*W, 3]` uint8 to MP4; returns True on success."""
    if not frames_sbs:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_sbs[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(int(fps)),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "23",
            str(path),
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for fr in frames_sbs:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
            proc.stdin.close()
            if proc.wait() == 0 and path.is_file():
                return True
        except Exception:
            pass
    try:
        import imageio.v2 as imageio  # type: ignore

        with imageio.get_writer(str(path), fps=fps) as writer:
            for fr in frames_sbs:
                writer.append_data(fr)
        return path.is_file()
    except Exception:
        return False


def run_policy_agnostic_audit(plugin: Any, episode: Any, frames: int) -> dict[str, Any]:
    """Run `plugin.audit(priv, quality)` and capture structured pass/fail metrics without crashing."""
    priv = episode.privileged() if hasattr(episode, "privileged") else episode.summary()
    summary = episode.summary() if hasattr(episode, "summary") else {}
    quality = {"frames": int(frames), **summary}
    audit_passed = False
    audit_error: str | None = None
    audit_metrics: dict[str, Any] | None = None
    if plugin is not None and hasattr(plugin, "audit"):
        try:
            audit_metrics = plugin.audit(priv, quality)
            audit_passed = True
        except AssertionError as exc:
            audit_error = str(exc)
            audit_passed = False
    return {
        "priv": priv,
        "summary": summary,
        "audit_passed": audit_passed,
        "audit_error": audit_error,
        "audit_metrics": audit_metrics,
    }


def run_episode(env: Any, plugin: Any, output: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one closed-loop 61-D stereo evaluation episode and write benchmark-compatible sidecar JSON."""
    from websockets.sync.client import connect

    output.mkdir(parents=True, exist_ok=True)
    layout_id = int(env.current_env_seed_map[0])
    sidecar = output / f"episode_{layout_id:06d}.json"

    if plugin is not None:
        env.end_on_success = False
        # Keep full plugin.STEP_LIM headroom BEFORE plugin.Episode(env) so prep routines like
        # Task 5 Place's `prepare_standing_beverage_hold(env)` (~250-350 sim steps) never hit a
        # short `--max-steps` smoke cap before frame 0!
        env.step_lim = max(int(getattr(env, "step_lim", 0) or 0), int(plugin.STEP_LIM))

    # CRITICAL: invoke plugin.Episode(env) BEFORE frame 0 env.get_obs()!
    # For Task 5 Place (`g1d_place_beverage_sharpa`), Episode.__init__ runs
    # `prepare_standing_beverage_hold(env)` so the robot holds the drink aloft before Frame 0.
    episode = plugin.Episode(env) if plugin is not None else None
    if cfg.get("max_steps"):
        env.step_lim = int(cfg["max_steps"])
    elif plugin is not None:
        env.step_lim = int(plugin.STEP_LIM)
    obs = env.get_obs()

    task_name = plugin.TASK if plugin is not None else (cfg.get("task") or getattr(env, "task_name", ""))
    mode = "datagen_plugin_dex61" if plugin is not None else "task_reward_dex61"
    prompt, prompt_source = episode_prompt(env, obs, plugin, cfg.get("prompts"), layout_id)
    mobile_base = has_mobile_base(env)
    hand_limits = extract_hand_limits(env)
    hand_limit_clips = 0

    result: dict[str, Any] = {
        "task": task_name,
        "env_cfg": cfg.get("env_cfg"),
        "plugin": cfg.get("plugin"),
        "acceptance_mode": mode,
        "layout_seed": int(getattr(env, "eval_seed", cfg.get("seed", 0))),
        "seed": int(getattr(env, "eval_seed", cfg.get("seed", 0))),
        "layout_id": layout_id,
        "server": cfg["server"],
        "action_dim": ACTION_DIM,
        "state_dim": STATE_DIM,
        "cameras": list(STEREO_CAMERAS.keys()),
        "mobile_base_locked": mobile_base,
        "smooth_sigma": float(cfg.get("smooth_sigma", 0.0)),
        "blend_steps": int(cfg.get("blend_steps", 0)),
        "exec_steps": cfg.get("exec_steps"),
        "prompt": prompt,
        "prompt_source": prompt_source,
    }
    if plugin is not None:
        result["acceptance_version"] = getattr(plugin, "ACCEPTANCE", None)

    if episode is not None and getattr(episode, "reject", None):
        result.update(
            accepted=False,
            task_success=False,
            reason=str(episode.reject),
            audit_error=str(episode.reject),
            frames=0,
            **(episode.summary() if hasattr(episode, "summary") else {}),
        )
        sidecar.write_text(json.dumps(sanitize_json(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        env.success[0], env.end_flag[0] = False, True
        return result

    packb, unpackb = codec()
    frames = 0
    stable = 0
    infer_secs: list[float] = []
    server_infer_ms: list[float] = []
    trace: dict[str, list[Any]] = {"state": [], "raw": [], "command": [], "chunk": []}
    sbs_frames: list[np.ndarray] = []
    save_video = bool(cfg.get("save_video", False))
    video_stride = max(1, int(cfg.get("video_stride", 1)))
    exec_steps_cfg = cfg.get("exec_steps")
    deterministic = bool(cfg.get("deterministic", False))
    seed_base = int(cfg.get("seed_offset", 0))
    hold_target = int(getattr(plugin, "HOLD", 15)) if plugin is not None else 0
    last_cmd: np.ndarray | None = None

    ws_kwargs: dict[str, Any] = {"max_size": None, "compression": None, "open_timeout": 60}
    sig_params = inspect.signature(connect).parameters
    if "ping_interval" in sig_params:
        ws_kwargs["ping_interval"] = None
    if "ping_timeout" in sig_params:
        ws_kwargs["ping_timeout"] = None

    with connect(cfg["server"], **ws_kwargs) as ws:
        meta = unpackb(ws.recv())
        if int(meta.get("action_dim", ACTION_DIM)) != ACTION_DIM:
            raise RuntimeError(f"Server action_dim={meta.get('action_dim')} != expected {ACTION_DIM}")

        while frames < env.step_lim and (plugin is None or stable < hold_target) and not env.end_flag[0]:
            req_seed = (seed_base + layout_id * 10000 + len(infer_secs)) if deterministic else None
            t0 = time.monotonic()
            ws.send(packb(build_request(obs, prompt, seed=req_seed)))
            reply = ws.recv()
            if isinstance(reply, str):
                raise RuntimeError(f"61-D policy server error:\n{reply}")
            infer_secs.append(time.monotonic() - t0)
            payload = unpackb(reply)
            timing = payload.get("server_timing") or {}
            if "infer_ms" in timing:
                server_infer_ms.append(float(timing["infer_ms"]))

            raw = np.asarray(payload["actions"], dtype=np.float64)
            if raw.ndim != 2 or raw.shape[1] != ACTION_DIM or not np.isfinite(raw).all():
                raise RuntimeError(
                    f"Invalid server action chunk: shape={raw.shape}, finite={bool(np.isfinite(raw).all())}"
                )
            smoothed = smooth_chunk61(
                raw,
                last_cmd,
                float(cfg.get("smooth_sigma", 0.0)),
                int(cfg.get("blend_steps", 0)),
            )
            n_exec = len(smoothed) if not exec_steps_cfg else min(int(exec_steps_cfg), len(smoothed))

            for raw_row, cmd_row in zip(raw[:n_exec], smoothed[:n_exec]):
                st61 = pack_state61(obs)
                exec_row, side_clips = clamp_action61(cmd_row, hand_limits=hand_limits)
                hand_limit_clips += side_clips
                trace["state"].append(st61)
                trace["raw"].append(raw_row.astype(np.float32))
                trace["command"].append(exec_row.astype(np.float32))
                trace["chunk"].append(len(infer_secs) - 1)
                if save_video and (frames % video_stride == 0):
                    left_img = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)[..., :3]
                    right_img = np.asarray(obs["vision"]["cam_head_right"]["color"], dtype=np.uint8)[..., :3]
                    sbs_frames.append(np.concatenate([left_img, right_img], axis=1))

                last_cmd = exec_row
                act = unpack_action61(exec_row, mobile_base=mobile_base)
                env.take_action(act)
                obs = env.get_obs()
                frames += 1
                if episode is not None:
                    stable = stable + 1 if episode.step() else 0
                if frames >= env.step_lim or (plugin is not None and stable >= hold_target) or env.end_flag[0]:
                    break

    if plugin is None and 0 in getattr(env, "unstable_envs", ()):
        result.update(accepted=False, task_success=False, reason="unstable", frames=frames)
        sidecar.write_text(json.dumps(sanitize_json(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return result

    task_ok = bool(env.task_success[0])
    audit_info = run_policy_agnostic_audit(plugin, episode, frames) if episode is not None else None
    if audit_info is not None:
        # Strict acceptance requires both policy-agnostic audit pass AND holding for plugin.HOLD frames
        # (or final audit pass when max_steps < STEP_LIM stopped early? No: keep honest benchmark rule!).
        accepted = bool(audit_info["audit_passed"] and stable >= hold_target)
    else:
        accepted = task_ok

    cmd_arr = (
        np.asarray(trace["command"], dtype=np.float32) if trace["command"] else np.zeros((0, ACTION_DIM), np.float32)
    )
    state_arr = np.asarray(trace["state"], dtype=np.float32) if trace["state"] else np.zeros((0, STATE_DIM), np.float32)
    action_stats = {
        "all_finite": bool(np.isfinite(cmd_arr).all() and np.isfinite(state_arr).all()),
        "cmd_min": float(cmd_arr.min()) if cmd_arr.size else None,
        "cmd_max": float(cmd_arr.max()) if cmd_arr.size else None,
        "cmd_abs_max": float(np.abs(cmd_arr).max()) if cmd_arr.size else None,
        "state_delta_l2_max": (
            float(np.linalg.norm(state_arr - state_arr[0:1], axis=1).max()) if len(state_arr) >= 2 else 0.0
        ),
        "hand_limit_clips": int(hand_limit_clips),
    }

    video_written: str | None = None
    if save_video and sbs_frames:
        vid_path = output / f"episode_{layout_id:06d}_stereo.mp4"
        if _write_stereo_video(vid_path, sbs_frames, fps=max(1, 30 // video_stride)):
            video_written = str(vid_path)

    if audit_info is not None:
        # Merge privileged + summary scalar keys at top level so downstream scorers
        # and `_classify_failure()` can inspect clearances, drink tilt/dz, and `audit_error` directly.
        result.update(audit_info["priv"])
        result.update(audit_info["summary"])
        result["audit_passed"] = bool(audit_info["audit_passed"])
        result["audit_error"] = audit_info["audit_error"]
        if audit_info["audit_metrics"] is not None:
            result["audit_metrics"] = audit_info["audit_metrics"]

    result.update(
        accepted=accepted,
        task_success=task_ok,
        frames=frames,
        stable_frames=stable,
        chunks=len(infer_secs),
        mean_chunk_seconds=float(np.mean(infer_secs)) if infer_secs else None,
        mean_server_infer_ms=float(np.mean(server_infer_ms)) if server_infer_ms else None,
        policy=meta.get("policy"),
        action_horizon=meta.get("action_horizon"),
        fast_path=meta.get("fast_path"),
        action_stats=action_stats,
        stereo_video=video_written,
    )
    clean_result = sanitize_json(result)
    sidecar.write_text(json.dumps(clean_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(sidecar.with_suffix(".npz"), **{k: np.asarray(v) for k, v in trace.items()})
    env.success[0], env.end_flag[0] = task_ok, True
    print(
        f"[remote_policy_dex61] layout {layout_id}: task={task_ok} strict={accepted} "
        f"frames={frames} chunks={len(infer_secs)} "
        f"mean_chunk={result['mean_chunk_seconds'] or 0.0:.3f}s "
        f"audit_err={result.get('audit_error') or 'none'}",
        flush=True,
    )
    return clean_result


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """In-process policy hook for `src/eval_client/main.py --policy_module scripts.g1d.remote_policy_dex61`."""
    del model_client
    cfg = json.loads(os.environ[ENV_KEY])
    plugin = importlib.import_module(cfg["plugin"]) if cfg.get("plugin") else None
    run_episode(TASK_ENV, plugin, Path(cfg["output"]), cfg)


def main() -> None:
    from scripts.datagen.collect import layout_files, plugin_name

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--env-cfg", required=True)
    parser.add_argument("--seed", type=int, required=True, help="layout seed folder (eval benchmark seed)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", required=True, help="ws://host:port of serve_ewam_g1d_dex61.py")
    parser.add_argument("--policy-name", default="ewam_dex61", help="eval_result/<task>/<policy-name>/...")
    parser.add_argument("--layout-ids", default="", help="comma-separated layout ids; default: all in seed")
    parser.add_argument("--plugin", default=None, help="plugin module under scripts/datagen/plugins/")
    parser.add_argument("--prompts", type=Path, default=None, help="optional JSON {layout_id: prompt}")
    parser.add_argument("--max-steps", type=int, default=0, help="override plugin STEP_LIM (e.g. 150-300 for smoke)")
    parser.add_argument("--exec-steps", type=int, default=0, help="steps executed per server chunk (0 = full chunk)")
    parser.add_argument("--smooth-sigma", type=float, default=0.0, help="Gaussian sigma over chunk (0 = off)")
    parser.add_argument("--blend-steps", type=int, default=0, help="chunk-boundary blend steps (0 = off)")
    parser.add_argument("--deterministic", action="store_true", help="send deterministic per-chunk noise seeds")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--save-video", action="store_true", help="save side-by-side stereo rollout MP4")
    parser.add_argument("--video-stride", type=int, default=1, help="frame stride for --save-video")
    parser.add_argument("--overwrite", action="store_true", help="re-run even if episode_<id>.json exists")
    args, remaining = parser.parse_known_args()

    files = layout_files(args.env_cfg, args.seed, args.task)
    wanted = [int(i) for i in args.layout_ids.split(",") if i.strip()] or list(range(len(files)))
    args.output.mkdir(parents=True, exist_ok=True)
    todo = wanted if args.overwrite else [i for i in wanted if not (args.output / f"episode_{i:06d}.json").exists()]
    if not todo:
        print(f"[remote_policy_dex61] nothing left to evaluate in {args.output}")
        return

    has_default_plugin = (ROOT / "scripts" / "datagen" / "plugins" / f"{args.task}.py").is_file()
    resolved_plugin = (
        plugin_name(args.plugin) if args.plugin else (plugin_name(args.task) if has_default_plugin else None)
    )
    cfg = {
        "plugin": resolved_plugin,
        "task": args.task,
        "env_cfg": args.env_cfg,
        "seed": args.seed,
        "output": str(args.output.resolve()),
        "server": args.server,
        "max_steps": int(args.max_steps) if args.max_steps > 0 else None,
        "exec_steps": int(args.exec_steps) if args.exec_steps > 0 else None,
        "smooth_sigma": float(args.smooth_sigma),
        "blend_steps": int(args.blend_steps),
        "deterministic": bool(args.deterministic),
        "seed_offset": int(args.seed_offset),
        "save_video": bool(args.save_video),
        "video_stride": int(args.video_stride),
        "prompts": json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else None,
    }
    os.environ[ENV_KEY] = json.dumps(cfg)
    os.environ["EVAL_NUM"] = str(len(todo))

    sys.argv = [
        str(ROOT / "src/eval_client/main.py"),
        "--env_cfg_type",
        args.env_cfg,
        "--task_name",
        args.task,
        "--seed",
        str(args.seed),
        "--layout_ids",
        ",".join(map(str, todo)),
        *remaining,
    ]
    if "--device_id" not in remaining:
        sys.argv += ["--device_id", "0"]
    sys.argv += [
        "--policy_name",
        args.policy_name,
        "--port",
        "0",
        "--policy_module",
        "scripts.g1d.remote_policy_dex61",
        "--additional_info",
        Path(args.output).name,
        "--headless",
        "--enable_cameras",
        "--kit_args",
        "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
