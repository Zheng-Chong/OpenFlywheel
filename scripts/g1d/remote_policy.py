"""Evaluate a G1-D policy served over the openpi-style msgpack WebSocket protocol of the real robot (OpenWAM's
scripts/serve_g1d.py): one metadata frame on connect, then observation/state (joint16: left arm 7, right arm 7, left
and right gripper in raw Dex1 units 0 closed .. 5.4 open) plus observation/images/{head_left,wrist_left,wrist_right}
in, actions [horizon, 16] absolute joint targets in the same order out.

Episodes run through src/eval_client/main.py with this module as the in-process policy (--policy_module), under the
datagen plugin's protocol: no end on the task's own success check, the plugin's step limit, and the episode stops
once the plugin's strict acceptance has held for its HOLD frames. A per-layout JSON records both the task check
(also the success counted in _result.json) and the strict acceptance.

Gripper: the sim training labels are the next frame's measured opening, which stalls at ~0.75 on a held cup while
the expert commanded 0. A predicted opening below --close-below is therefore sent as 0 (close); with --open-above set,
a closed gripper only reopens once the predicted opening exceeds --open-above (hysteresis band).

Usage (Isaac env, repo root; policy server already listening):
    PYTHONPATH=.:XPolicyLab python scripts/g1d/remote_policy.py --task g1d_pour_beans_measuring_cups \
        --env-cfg g1d_beans_collect --seed 900 --output output/policy_eval/probe --server ws://127.0.0.1:8001 \
        [--layout-ids 0,1] [--device cuda:1 --device_id 1]
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ENV_KEY = "ROBODOJO_REMOTE_POLICY"  # JSON config for the in-process policy; survives main.py's os.execv restarts
RAW_OPEN = 5.4  # Dex1 reading when fully open; sim gripper state and command are 0 closed .. 1 open
SETTLE = 10  # steps the --init-joints start is held before the episode's frames count
CAMERAS = {"cam_head": "head_left", "cam_left_wrist": "wrist_left", "cam_right_wrist": "wrist_right"}
RENDER_MODES = ("chunk", "full")
_LOCAL_VIDEO_COUNTS: dict[str, int] = {}


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _get_obs(env, *, render_cameras: bool = True):
    """Fetch observation; skip RTX camera rendering inside action chunks when render_cameras=False."""
    if render_cameras:
        return env.get_obs()
    state_only = getattr(env, "get_obs_state_only", None)
    if callable(state_only):
        return state_only()
    get_batch = getattr(env, "get_obs_batch", None)
    if callable(get_batch):
        try:
            return get_batch(env_idx_list=[0], render_cameras=False)[0]
        except TypeError:
            pass
    try:
        return env.get_obs(render_cameras=False)
    except TypeError:
        return env.get_obs()


def _resolve_video_plan(env, output: Path, cfg: dict):
    """Decide whether this episode records video and whether intermediate steps render cameras.

    Returns ``(render_mode, record_this_episode, full_rate_render, video_on_fail, refund_fn)``.
    """
    render_mode = str(cfg.get("render_mode") or "chunk").strip().lower()
    if render_mode not in RENDER_MODES:
        raise ValueError(f"render_mode must be one of {RENDER_MODES}, got {render_mode!r}")
    video_on_fail = _parse_bool(cfg.get("video_on_fail", False))
    raw_limit = cfg.get("video_limit", None)
    if raw_limit is None:
        eff_limit = -1 if (render_mode == "full" or video_on_fail) else 0
    else:
        eff_limit = int(raw_limit)

    base_record = bool(getattr(env, "_base_record_video", getattr(env, "record_video", False)))
    queue = getattr(getattr(env, "seed_manager", None), "queue", None)
    active_item = getattr(env, "active_eval_item", None)
    item_id = active_item.get("item_id") if isinstance(active_item, dict) else None
    budget_key = str(output.resolve())

    reserved = False
    if base_record and eff_limit != 0:
        if queue is not None and hasattr(queue, "reserve_video_slot"):
            try:
                reserved = bool(queue.reserve_video_slot(eff_limit, item_id=item_id))
            except TypeError:
                reserved = bool(queue.reserve_video_slot(eff_limit))
        elif eff_limit < 0:
            reserved = True
        else:
            used = _LOCAL_VIDEO_COUNTS.get(budget_key, 0)
            if used < eff_limit:
                _LOCAL_VIDEO_COUNTS[budget_key] = used + 1
                reserved = True

    def refund():
        nonlocal reserved
        if not reserved:
            return
        reserved = False
        if eff_limit <= 0:
            return
        if queue is not None and hasattr(queue, "refund_video_slot"):
            try:
                queue.refund_video_slot(item_id=item_id)
            except TypeError:
                queue.refund_video_slot()
        else:
            cur = _LOCAL_VIDEO_COUNTS.get(budget_key, 0)
            if cur > 0:
                _LOCAL_VIDEO_COUNTS[budget_key] = cur - 1

    record_this_episode = bool(base_record and reserved)
    full_rate_render = (render_mode == "full") or (record_this_episode and not video_on_fail and eff_limit > 0)

    if hasattr(env, "record_video"):
        env.record_video = record_this_episode
    if hasattr(env, "discard_episode_video"):
        env.discard_episode_video = False
    if hasattr(env, "video_fps_override"):
        # Chunk-keyframe videos render 1 frame per action chunk; encode at ~2 fps so playback is watchable.
        env.video_fps_override = 2 if (record_this_episode and not full_rate_render) else None

    return render_mode, record_this_episode, full_rate_render, video_on_fail, refund


def codec():
    """msgpack with numpy arrays as {__ndarray__, data, dtype, shape} maps (openpi msgpack_numpy)."""
    import msgpack

    def pack(obj):
        if isinstance(obj, np.ndarray):
            return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
        if isinstance(obj, np.generic):
            return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
        return obj

    def unpack(obj):
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
        return obj

    return lambda o: msgpack.packb(o, default=pack), lambda b: msgpack.unpackb(b, object_hook=unpack)


def arm_keys(env):
    """{side: (arm key, gripper key)} of the target arms."""
    rm = env.robot_manager
    return {
        r.arm_name.split("_")[0]: (rm.process_name(r.arm_name), rm.process_name(r.gripper_name))
        for r in rm.robot_list
        if r.type == "target"
    }


def joint16(obs, keys):
    state = [np.asarray(obs["state"][keys[s][0]], np.float32).reshape(7) for s in ("left", "right")]
    grips = [float(np.asarray(obs["state"][keys[s][1]]).reshape(-1)[0]) * RAW_OPEN for s in ("left", "right")]
    return np.concatenate([*state, np.float32(grips)])


def finger_joints(env):
    """[[left finger 1, finger 2], [right finger 1, finger 2]] joint positions (m) of env 0."""
    rm = env.robot_manager
    rows = {}
    for idx, robot in enumerate(rm.robot_list):
        if robot.type == "target":
            q = rm.robot_key[idx].data.joint_pos[0, robot.gripper_joint_indices]
            rows[robot.arm_name.split("_")[0]] = q.cpu().numpy().astype(np.float32)
    return np.stack([rows["left"], rows["right"]])


def request(env, obs, keys, prompt=None):
    msg = {"observation/state": joint16(obs, keys)}
    if prompt is not None:
        msg["prompt"] = prompt
    for camera, name in CAMERAS.items():
        msg[f"observation/images/{name}"] = np.ascontiguousarray(obs["vision"][camera]["color"], dtype=np.uint8)
    return msg


def smooth_chunk(chunk, last, sigma, blend):
    """Arm joints only: Gaussian low-pass over the chunk, then a linear blend of its first `blend` rows from the
    previous command `last`. The chunks carry step-to-step noise ~10x the expert's and jump at chunk boundaries."""
    from scipy.ndimage import gaussian_filter1d

    chunk = chunk.copy()
    if sigma > 0:
        chunk[:, :14] = gaussian_filter1d(chunk[:, :14], sigma, axis=0, mode="nearest")
    if blend > 0 and last is not None:
        n = min(blend, len(chunk))
        w = (1 - np.arange(1, n + 1) / (blend + 1))[:, None]
        chunk[:n, :14] = w * last[:14] + (1 - w) * chunk[:n, :14]
    return chunk


def to_action(row, keys, close_below, latch=None, open_above=None):
    """Map one 16D action row to env actions.

    When ``latch`` ({side: bool}) and ``open_above`` are provided, a closed gripper stays closed until the predicted
    opening reaches or exceeds ``open_above`` (hysteresis band ``[close_below, open_above)``).
    """
    action = {}
    for side, (arm, grip) in keys.items():
        sl, g = (slice(0, 7), 14) if side == "left" else (slice(7, 14), 15)
        opening = float(np.clip(row[g] / RAW_OPEN, 0, 1))
        action[arm] = np.asarray(row[sl], np.float64)
        closed = opening < close_below
        if latch is not None and open_above is not None:
            closed = closed or (latch.get(side, False) and opening < open_above)
            latch[side] = closed
        action[grip] = [0.0 if closed else opening]
    return action


def place_arms(env, keys, q14, close_below, settle=SETTLE):
    """Put the target arms at q14 [L7, R7] (rad), grippers open, and hold them there for `settle` steps."""
    import torch

    rm = env.robot_manager
    for idx, robot in enumerate(rm.robot_list):
        if robot.type != "target":
            continue
        key = rm.robot_key[idx]
        side = robot.arm_name.split("_")[0]
        q = torch.tensor([q14[:7] if side == "left" else q14[7:]], dtype=torch.float32, device=key.device)
        key.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=robot.arm_joint_indices)
        key.set_joint_position_target(q, joint_ids=robot.arm_joint_indices)
    hold = to_action(np.r_[q14, RAW_OPEN, RAW_OPEN], keys, close_below)
    for _ in range(settle):
        env.take_action(hold)


def episode_prompt(env, obs, plugin, prompts, layout_id):
    """(prompt sent with every request, where it came from): --prompts, else the layout's own "Instruction" (benchmark
    layouts carry their per-layout, e.g. language-perturbed, instruction there), else for plugin-less tasks the
    env's instruction; (None, None) leaves the server on its default."""
    if (prompt := (prompts or {}).get(str(layout_id))) is not None:
        return str(prompt), "prompts"
    layouts = getattr(getattr(getattr(env, "scene_manager", None), "layout_manager", None), "saved_layouts", None)
    layout = (layouts or [None])[0] or {}
    if isinstance(layout.get("Instruction"), str) and layout["Instruction"].strip():
        return layout["Instruction"], "layout"
    if plugin is None and obs.get("instruction"):
        return str(obs["instruction"]), "env"
    return None, None


def run_episode(env, plugin, output, cfg):
    from websockets.sync.client import connect

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layout_id = env.current_env_seed_map[0]
    sidecar = output / f"episode_{layout_id:06d}.json"
    task_end = bool(cfg.get("task_end", False)) and plugin is not None
    hold = 10**9 if task_end else (plugin.HOLD if plugin is not None else 0)
    if plugin is not None:
        env.end_on_success = task_end  # strict acceptance needs the beans settled after the task check fires
        if not task_end:
            env.step_lim = plugin.STEP_LIM
    render_mode, record_this_episode, full_rate_render, video_on_fail, refund_video = _resolve_video_plan(
        env, output, cfg
    )
    try:
        start = (cfg.get("init_joints") or {}).get(str(layout_id))
        if start is not None:
            settle = cfg.get("settle_steps", SETTLE)
            env.step_lim += settle
            place_arms(env, arm_keys(env), start, cfg["close_below"], settle)
        episode = plugin.Episode(env) if plugin is not None else None
        task_name = plugin.TASK if plugin is not None else cfg.get("task") or getattr(env, "task_name", "")
        mode = "datagen_plugin" if plugin is not None else "task_reward"
        result = dict(task=task_name, acceptance_mode=mode, layout_seed=int(env.eval_seed))
        if plugin is not None:
            result["acceptance_version"] = "task" if task_end else plugin.ACCEPTANCE
            if task_end:
                result.update(counted_by=plugin.TASK, step_lim=env.step_lim)
        result.update(layout_id=layout_id, server=cfg["server"], close_below=cfg["close_below"])
        if cfg.get("open_above") is not None:
            result["open_above"] = cfg["open_above"]
        result.update(smooth_sigma=cfg["smooth_sigma"], blend_steps=cfg["blend_steps"], start_joints=start)
        result.update(render_mode=render_mode)
        if episode is not None and episode.reject and task_end:
            result["start_note"] = episode.reject
        elif episode is not None and episode.reject:
            prompt, source = episode_prompt(env, {}, plugin, cfg.get("prompts"), layout_id)
            result.update(prompt=prompt, prompt_source=source)
            if hasattr(env, "discard_episode_video"):
                env.discard_episode_video = True
            refund_video()
            result.update(accepted=False, reason=episode.reject, video_saved=False, **episode.summary())
            sidecar.write_text(json.dumps(result, indent=2) + "\n")
            env.success[0], env.end_flag[0] = False, True
            return

        ep_t0 = time.monotonic()
        sim_step_s, render_obs_s, rendered_frames = 0.0, 0.0, 0
        keys = arm_keys(env)
        packb, unpackb = codec()
        frames, stable, infer = 0, 0, []
        # joint16 (raw gripper units): state, server row, sent row; fingers: both finger joints of each gripper (m)
        trace = dict(state=[], raw=[], command=[], chunk=[], fingers=[])
        last = None
        latch: dict[str, bool] = {}
        open_above = cfg.get("open_above")
        with connect(cfg["server"], max_size=None, compression=None, open_timeout=60) as ws:
            meta = unpackb(ws.recv())
            if record_this_episode and not full_rate_render and hasattr(env, "video_fps_override"):
                collect_freq = getattr(getattr(env, "obs_manager", None), "collect_freq", None)
                horizon = meta.get("action_horizon") if isinstance(meta, dict) else None
                try:
                    if collect_freq and horizon and float(collect_freq) > 0 and float(horizon) > 0:
                        env.video_fps_override = max(1, int(round(float(collect_freq) / float(horizon))))
                except (TypeError, ValueError):
                    pass
            t_obs = time.monotonic()
            obs = _get_obs(env, render_cameras=True)
            render_obs_s += time.monotonic() - t_obs
            rendered_frames += 1
            prompt, source = episode_prompt(env, obs, plugin, cfg.get("prompts"), layout_id)
            result.update(prompt=prompt, prompt_source=source)
            while frames < env.step_lim and (plugin is None or stable < hold) and not env.end_flag[0]:
                t0 = time.monotonic()
                ws.send(packb(request(env, obs, keys, prompt)))
                reply = ws.recv()
                if isinstance(reply, str):
                    raise RuntimeError(f"policy server error:\n{reply}")
                infer.append(time.monotonic() - t0)
                raw = np.asarray(unpackb(reply)["actions"], np.float64)
                chunk_len = len(raw)
                if chunk_len == 0:
                    raise RuntimeError("policy server returned an empty action chunk")
                smoothed = smooth_chunk(raw, last, cfg["smooth_sigma"], cfg["blend_steps"])
                for step_idx, (raw_row, row) in enumerate(zip(raw, smoothed)):
                    trace["state"].append(joint16(obs, keys))
                    trace["raw"].append(raw_row)
                    trace["command"].append(row)
                    trace["chunk"].append(len(infer) - 1)
                    trace["fingers"].append(finger_joints(env))
                    last = row
                    t_sim = time.monotonic()
                    action = to_action(row, keys, cfg["close_below"], latch, open_above)
                    if episode is not None and hasattr(episode, "record_action"):
                        episode.record_action(action)
                    env.take_action(action)
                    frames += 1
                    stable = (stable + 1 if episode.step() else 0) if episode is not None else 0
                    sim_step_s += time.monotonic() - t_sim
                    done = frames >= env.step_lim or (plugin is not None and stable >= hold) or env.end_flag[0]
                    is_chunk_end = step_idx + 1 == chunk_len
                    already_rendered_end = bool(
                        done and getattr(env, "_last_frame_rendered", None) and env._last_frame_rendered[0]
                    )
                    if already_rendered_end:
                        rendered_frames += 1
                        last_dts = getattr(env, "_last_frame_render_seconds", None)
                        dt_last = float(last_dts[0]) if last_dts else 0.0
                        if dt_last > 0:
                            sim_step_s = max(0.0, sim_step_s - dt_last)
                            render_obs_s += dt_last
                    need_render = (
                        (full_rate_render and not done)
                        or (is_chunk_end and not done)
                        or (done and record_this_episode and not already_rendered_end)
                    )
                    if not done or need_render:
                        t_obs = time.monotonic()
                        obs = _get_obs(env, render_cameras=need_render)
                        dt_obs = time.monotonic() - t_obs
                        if need_render:
                            render_obs_s += dt_obs
                            rendered_frames += 1
                        else:
                            sim_step_s += dt_obs
                    if done:
                        break
        if plugin is None and 0 in getattr(env, "unstable_envs", ()):
            if hasattr(env, "discard_episode_video"):
                env.discard_episode_video = True
            refund_video()
            result.update(accepted=False, task_success=False, reason="unstable", frames=frames, video_saved=False)
            sidecar.write_text(json.dumps(result, indent=2) + "\n")
            return
        task_ok = bool(env.task_success[0])
        accepted = task_ok if (plugin is None or task_end) else (stable >= plugin.HOLD)
        keep_video = bool(record_this_episode and (not video_on_fail or not accepted))
        if record_this_episode and not keep_video:
            if hasattr(env, "discard_episode_video"):
                env.discard_episode_video = True
            refund_video()
        infer_total_s = float(sum(infer))
        ep_total_s = time.monotonic() - ep_t0
        n_chunks = len(infer)
        result.update(
            accepted=accepted,
            task_success=task_ok,
            frames=frames,
            rendered_frames=rendered_frames,
            video_saved=keep_video,
            stable_frames=stable,
            chunks=n_chunks,
            mean_chunk_seconds=float(np.mean(infer)) if infer else None,
            sim_step_seconds=round(sim_step_s, 6),
            render_obs_seconds=round(render_obs_s, 6),
            infer_seconds=round(infer_total_s, 6),
            episode_seconds=round(ep_total_s, 6),
            mean_sim_step_ms=round(sim_step_s / frames * 1000.0, 3) if frames else None,
            mean_render_obs_ms=round(render_obs_s / rendered_frames * 1000.0, 3) if rendered_frames else None,
            mean_infer_chunk_ms=round(infer_total_s / n_chunks * 1000.0, 3) if n_chunks else None,
            mean_sim_chunk_ms=round((sim_step_s + render_obs_s) / n_chunks * 1000.0, 3) if n_chunks else None,
            policy=meta.get("policy"),
            action_horizon=meta.get("action_horizon"),
            **(episode.summary() if episode is not None else {}),
        )
        sidecar.write_text(json.dumps(result, indent=2) + "\n")
        if task_end and episode is not None:
            hist = getattr(episode, "history", {})
            if "cup_poses" in hist:
                trace["cup_poses"] = hist["cup_poses"]
            if "counts" in hist:
                trace["counts"] = hist["counts"]
        np.savez_compressed(sidecar.with_suffix(".npz"), **{k: np.asarray(v) for k, v in trace.items()})
        env.success[0], env.end_flag[0] = task_ok, True
        print(
            f"[remote_policy] layout {layout_id}: task={task_ok} strict={accepted} mode={mode} "
            f"frames={frames} rendered={rendered_frames} render_mode={render_mode}"
        )
    except BaseException:
        if hasattr(env, "discard_episode_video"):
            env.discard_episode_video = True
        refund_video()
        raise


def eval_one_episode(TASK_ENV, model_client):
    """Policy entry for main.py --policy_module scripts.g1d.remote_policy."""
    cfg = json.loads(os.environ[ENV_KEY])
    item = getattr(TASK_ENV, "active_eval_item", None)
    if item is not None:
        output = Path(item["output"])
        item_plugin = item.get("plugin")
        if item_plugin and "." not in item_plugin:
            item_plugin = f"scripts.datagen.plugins.{item_plugin}"
        plugin = importlib.import_module(item_plugin) if item_plugin else None
        ep_cfg = {**cfg, "task": item.get("task") or cfg.get("task")}
    else:
        output = Path(cfg["output"])
        plugin = importlib.import_module(cfg["plugin"]) if cfg.get("plugin") else None
        ep_cfg = cfg
    run_episode(TASK_ENV, plugin, output, ep_cfg)


def main():
    from scripts.datagen.collect import layout_files, plugin_name

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--env-cfg", required=True)
    parser.add_argument("--seed", type=int, required=True, help="layout seed folder (not marked train)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", required=True, help="ws://host:port of the policy server")
    parser.add_argument("--policy-name", default="remote_policy", help="eval_result/<task>/<policy-name>/...")
    parser.add_argument("--layout-ids", default="", help="comma-separated; default: every layout in the folder")
    parser.add_argument("--close-below", type=float, default=0.87, help="predicted opening below this closes")
    parser.add_argument(
        "--open-above", type=float, default=None, help="a closed gripper reopens only above this opening"
    )
    parser.add_argument("--smooth-sigma", type=float, default=0.0, help="Gaussian sigma (actions) over each chunk")
    parser.add_argument("--blend-steps", type=int, default=0, help="rows blended from the previous command")
    parser.add_argument(
        "--render-mode",
        choices=RENDER_MODES,
        default="chunk",
        help="chunk: skip intermediate RTX renders inside action chunks (default); full: render every action step",
    )
    parser.add_argument(
        "--video-limit",
        type=int,
        default=None,
        help="Max MP4 videos to save (0=none, -1=all, N>0=first N episodes; default: 0 in chunk mode, all in full)",
    )
    parser.add_argument(
        "--video-on-fail",
        nargs="?",
        const="1",
        default="0",
        help="Keep MP4 videos only for failed episodes (flag or 0/1)",
    )
    parser.add_argument(
        "--init-joints", type=Path, help="JSON {layout id: [L7, R7] arm joints}: each listed episode starts there"
    )
    parser.add_argument(
        "--settle-steps", type=int, default=SETTLE, help="steps an --init-joints start is held (beans settle too)"
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        help="JSON {layout id: instruction} sent as the request's prompt (else the layout's Instruction, if any)",
    )
    parser.add_argument(
        "--plugin", help="plugin under scripts/datagen/plugins for the acceptance (default: the task's)"
    )
    parser.add_argument(
        "--plugin-task",
        help="datagen plugin that counts the beans when --task has none; the episode then ends on the task's own"
        " success check within the task's step limit (benchmark protocol)",
    )
    args, remaining = parser.parse_known_args()
    eval_queue_path = os.environ.get("OFW_EVAL_QUEUE", "").strip()
    args.output.mkdir(parents=True, exist_ok=True)
    todo: list[int] = []
    if not eval_queue_path:
        files = layout_files(args.env_cfg, args.seed, args.task)
        wanted = [int(i) for i in args.layout_ids.split(",") if i.strip()] or range(len(files))
        todo = [i for i in wanted if not (args.output / f"episode_{i:06d}.json").exists()]
        if not todo:
            print(f"[remote_policy] nothing left to evaluate in {args.output}")
            return
    has_plugin = (ROOT / "scripts" / "datagen" / "plugins" / f"{args.task}.py").is_file()
    eff_plugin = args.plugin_task or args.plugin
    cfg = dict(
        plugin=plugin_name(eff_plugin) if eff_plugin else plugin_name(args.task) if has_plugin else None,
        task=args.task,
        task_end=bool(args.plugin_task),
        output=str(args.output.resolve()),
        server=args.server,
        render_mode=args.render_mode,
        video_limit=args.video_limit,
        video_on_fail=_parse_bool(args.video_on_fail),
    )
    cfg.update(
        close_below=args.close_below,
        open_above=args.open_above,
        smooth_sigma=args.smooth_sigma,
        blend_steps=args.blend_steps,
    )
    cfg.update(init_joints=json.loads(args.init_joints.read_text()) if args.init_joints else None)
    cfg.update(settle_steps=args.settle_steps)
    cfg.update(prompts=json.loads(args.prompts.read_text()) if args.prompts else None)
    os.environ[ENV_KEY] = json.dumps(cfg)
    if not eval_queue_path:
        os.environ["EVAL_NUM"] = str(len(todo))
    sys.argv = [str(ROOT / "src/eval_client/main.py"), "--env_cfg_type", args.env_cfg, "--task_name", args.task]
    sys.argv += ["--seed", str(args.seed)]
    if not eval_queue_path:
        sys.argv += ["--layout_ids", ",".join(map(str, todo))]
    sys.argv += [*remaining]
    if "--device_id" not in remaining:
        sys.argv += ["--device_id", "0"]
    sys.argv += ["--policy_name", args.policy_name, "--port", "0", "--policy_module", "scripts.g1d.remote_policy"]
    sys.argv += ["--additional_info", Path(args.output).name, "--headless", "--enable_cameras"]
    sys.argv += [
        "--kit_args",
        "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
