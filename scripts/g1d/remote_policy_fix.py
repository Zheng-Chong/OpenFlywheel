"""Compatibility shim: gripper hysteresis (``--open-above``) and ``--plugin-task`` now live in ``remote_policy.py``."""

from scripts.g1d.remote_policy import (  # noqa: F401
    CAMERAS,
    ENV_KEY,
    RAW_OPEN,
    RENDER_MODES,
    ROOT,
    SETTLE,
    arm_keys,
    codec,
    episode_prompt,
    eval_one_episode,
    finger_joints,
    joint16,
    main,
    place_arms,
    request,
    run_episode,
    smooth_chunk,
    to_action,
)

__all__ = [
    "CAMERAS",
    "ENV_KEY",
    "RAW_OPEN",
    "RENDER_MODES",
    "ROOT",
    "SETTLE",
    "arm_keys",
    "codec",
    "episode_prompt",
    "eval_one_episode",
    "finger_joints",
    "joint16",
    "main",
    "place_arms",
    "request",
    "run_episode",
    "smooth_chunk",
    "to_action",
]

if __name__ == "__main__":
    main()
