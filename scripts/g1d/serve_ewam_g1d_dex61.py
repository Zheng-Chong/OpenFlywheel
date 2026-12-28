#!/usr/bin/env python3
"""Serve a 61-D head-stereo EWAM G1-D Sharpa Wave policy over openpi-style msgpack WebSocket.

Matches the `ewam-g1d-dex-stereo-midtrain-32g` (and Stage-2 beverage fine-tune) training contract:
  - State / Action (61-D float32, radians / meters):
      [0:7]   left_arm_joint_state   (7D)
      [7:29]  left_ee_joint_state    (22D Sharpa Wave)
      [29:36] right_arm_joint_state  (7D)
      [36:58] right_ee_joint_state   (22D Sharpa Wave)
      [58:61] waist_yaw, waist_pitch, lift_height (3D)
  - Cameras: head-stereo pair (`head_left`, `head_right` — also accepts `cam_high`/`cam_high_right`
    or `cam_head`/`cam_head_right`), stitched horizontally onto `video_hw=(288, 768)` (two 288x384
    panels, exact 0.6x scale of 480x640 with zero padding).
  - Normalization: `StandardNormalizer` loaded from `--norm-stats <path.json>` (so Stage-2 fine-tuned
    checkpoints plug in their recomputed beverage norm stats cleanly).
  - Chunking: `action_chunk_size=16` model actions at stride `global_downsample_rate=3` -> upsampled
    to `horizon` (default 48) control steps at 30 Hz.
  - Language: UMT5-XXL embeddings keyed by `sha1(prompt)` from `--t5-cache`; on cache miss, encodes
    on-the-fly via Wan2.2's UMT5-XXL and caches atomically.
  - Acceleration: uses `inference.fast_ewam.FastEwam` (CUDA-graphed trimodal denoiser with
    `qwen3_module.extract_per_layer_features`) when `--fast` (or `EWAM_FAST=1`) is enabled, with
    `--no-fast` fallback to `Ewam.inference_step(..., skip_decode=True)` (PyTorch SDPA works without
    `flash_attn`).

Wire contract (client = `scripts/g1d/remote_policy_dex61.py`):
  HTTP  GET /healthz -> 200 OK
  WS    connect      -> server sends metadata msgpack map
  WS    request      -> {"observation/state": float32[61],
                         "observation/images/head_left": uint8[H,W,3] | jpeg bytes,
                         "observation/images/head_right": uint8[H,W,3] | jpeg bytes,
                         "prompt": str, ["seed": int]}
  WS    reply        -> {"actions": float32[horizon, 61],
                         "server_timing": {"infer_ms": float, ...}}
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import http
import io
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image

G1D_STATE_DIM = 61
G1D_ACTION_DIM = 61
DEFAULT_VIDEO_HW = (288, 768)
DEFAULT_DOWNSAMPLE_RATE = 3
DEFAULT_CHUNK_SIZE = 16
DEFAULT_HORIZON = 48
DEFAULT_STEPS = 10
DEFAULT_STD_FLOOR = 1e-4
DEFAULT_MAX_VLM_LEN = 768
DEFAULT_MAX_CTX_CACHE = 16
T5_MAX_TOKENS = 512
T5_HIDDEN_DIM = 4096

STATE_KEY = "observation/state"
IMAGE_PREFIX = "observation/images/"
LEFT_IMAGE_CANDIDATES = (
    "observation/images/head_left",
    "observation/images/cam_high",
    "observation/images/cam_head",
    "head_left",
    "cam_high",
    "cam_head",
)
RIGHT_IMAGE_CANDIDATES = (
    "observation/images/head_right",
    "observation/images/cam_high_right",
    "observation/images/cam_head_right",
    "head_right",
    "cam_high_right",
    "cam_head_right",
)
STATE_KEYS_61D = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
    "waist_joint_state",
    "lift_joint_state",
)

log = logging.getLogger("ewam_dex61")


def codec():
    """OpenPI-compatible msgpack + numpy array pack/unpack functions."""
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
        functools.partial(msgpack.packb, default=pack),
        functools.partial(msgpack.unpackb, object_hook=unpack),
    )


def decode_frame(value: Any) -> np.ndarray:
    """Decode uint8 HWC/CHW ndarray or JPEG/PNG bytes into contiguous HWC uint8 RGB."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            import cv2  # type: ignore

            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                return np.ascontiguousarray(bgr[..., ::-1], dtype=np.uint8)
        except Exception:
            pass
        with Image.open(io.BytesIO(raw)) as im:
            return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))

    arr = np.asarray(value)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3-D RGB frame, got shape {arr.shape}")
    if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel RGB frame, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        if arr.size and float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def resize_with_padding(frame: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Aspect-preserving resize + centered black padding (matches `data/utils/image_utils.py`)."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Invalid target_hw {target_hw}")
    img = decode_frame(frame)
    orig_h, orig_w = img.shape[:2]
    if orig_h == target_h and orig_w == target_w:
        return img
    scale = min(target_h / orig_h, target_w / orig_w)
    new_h = max(1, int(round(orig_h * scale)))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = min(new_h, target_h)
    new_w = min(new_w, target_w)

    resized: np.ndarray | None = None
    try:
        import cv2  # type: ignore

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    except Exception:
        resized = None
    if resized is None:
        pil_res = Image.fromarray(img).resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        resized = np.asarray(pil_res, dtype=np.uint8)

    if new_h == target_h and new_w == target_w:
        return np.ascontiguousarray(resized, dtype=np.uint8)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def stitch_stereo_horizontal(
    left_rgb: Any,
    right_rgb: Any,
    video_hw: tuple[int, int] = DEFAULT_VIDEO_HW,
) -> np.ndarray:
    """Stitch left + right stereo frames horizontally into uint8 `[H, W, 3]`.

    Matches `data/ofw_g1d_dex/g1d_dex_dataset.py::stitch_stereo_horizontal` (default `(288, 768)`
    -> left panel `[:, :384]`, right panel `[:, 384:]`, exact 0.6x scale of 480x640 with 0 padding).
    """
    height, width = int(video_hw[0]), int(video_hw[1])
    split = width // 2
    if height <= 0 or split <= 0:
        raise ValueError(f"Invalid stereo video_hw {video_hw}")
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :split] = resize_with_padding(left_rgb, (height, split))
    canvas[:, split:] = resize_with_padding(right_rgb, (height, width - split))
    return canvas


class StandardNormalizer:
    """Per-dimension `(x - mean) / std` with `std_floor` (matches `g1d_dex_dataset.StandardNormalizer`)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, *, std_floor: float = DEFAULT_STD_FLOOR) -> None:
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        raw_std = np.asarray(std, dtype=np.float32).reshape(-1)
        if self.mean.shape != raw_std.shape:
            raise ValueError(f"mean shape {self.mean.shape} != std shape {raw_std.shape}")
        if not (np.isfinite(self.mean).all() and np.isfinite(raw_std).all()):
            raise ValueError("Normalizer mean/std must be finite")
        if (raw_std < 0.0).any():
            raise ValueError("Normalizer std must be non-negative")
        self.std = np.maximum(raw_std, float(std_floor)).astype(np.float32)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def normalize(self, value: np.ndarray, *, clip: float = 0.0) -> np.ndarray:
        arr = (np.asarray(value, dtype=np.float32) - self.mean) / self.std
        if clip > 0.0:
            arr = np.clip(arr, -float(clip), float(clip))
        return arr.astype(np.float32)

    def denormalize(self, value: np.ndarray) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        return (arr * self.std + self.mean).astype(np.float32)


def load_norm_stats(
    path: str | Path,
    *,
    expected_dim: int = G1D_ACTION_DIM,
    std_floor: float = DEFAULT_STD_FLOOR,
) -> tuple[StandardNormalizer, StandardNormalizer]:
    """Load `(action_normalizer, state_normalizer)` from a G1-D norm stats JSON file."""
    stats_path = Path(path)
    if not stats_path.is_file():
        raise FileNotFoundError(f"Norm stats file not found: {stats_path}")
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    if "action" not in payload:
        raise ValueError(f"Norm stats {stats_path} missing 'action' entry")
    act = payload["action"]
    st = payload.get("observation.state") or payload.get("state")
    if st is None:
        raise ValueError(f"Norm stats {stats_path} missing 'state' / 'observation.state' entry")

    action_norm = StandardNormalizer(act["mean"], act["std"], std_floor=std_floor)
    state_norm = StandardNormalizer(st["mean"], st["std"], std_floor=std_floor)
    if action_norm.dim != expected_dim or state_norm.dim != expected_dim:
        raise ValueError(
            f"{stats_path} dims action={action_norm.dim}, state={state_norm.dim} != expected {expected_dim}"
        )
    return action_norm, state_norm


def upsample_action_chunk(
    state: np.ndarray,
    chunk: np.ndarray,
    *,
    downsample_rate: int = DEFAULT_DOWNSAMPLE_RATE,
    horizon: int | None = None,
    include_current_state: bool = True,
) -> np.ndarray:
    """Upsample a downsampled `[T, D]` action chunk to control rate (`T * downsample_rate`, truncated to `horizon`).

    During training (`g1d_dex_dataset.py`), model action index `i` (`0..T-1`) predicts the action at
    `t + (i + 1) * downsample_rate`. With `include_current_state=True`, linear interpolation uses knot
    `t=0` at `state` and knots `t=stride, 2*stride, ..., T*stride` at `chunk[0..T-1]`, evaluated at
    `t = 1, 2, ..., T*stride`.
    """
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Action chunk must be 2-D [T, D] with T > 0, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Model predicted non-finite values in action chunk")
    stride = int(downsample_rate)
    if stride < 1:
        raise ValueError(f"downsample_rate must be >= 1, got {stride}")

    t_steps, dim = arr.shape
    if stride == 1:
        dense = arr
    elif include_current_state:
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        if st.shape != (dim,):
            raise ValueError(f"state shape {st.shape} != action dim ({dim},)")
        if not np.isfinite(st).all():
            raise ValueError("Input state contains non-finite values")
        xs = np.arange(t_steps + 1, dtype=np.float64) * stride
        knots = np.concatenate([st[None, :], arr], axis=0)
        tq = np.arange(1, t_steps * stride + 1, dtype=np.float64)
        dense = np.stack([np.interp(tq, xs, knots[:, j]) for j in range(dim)], axis=1).astype(np.float32)
    else:
        xs = np.arange(t_steps, dtype=np.float64)
        tq = np.linspace(0.0, t_steps - 1, t_steps * stride, dtype=np.float64)
        dense = np.stack([np.interp(tq, xs, arr[:, j]) for j in range(dim)], axis=1).astype(np.float32)

    if horizon is not None:
        h = int(horizon)
        if h <= 0:
            raise ValueError(f"horizon must be > 0, got {h}")
        dense = dense[:h]
    return np.ascontiguousarray(dense, dtype=np.float32)


def resolve_checkpoint_file(ckpt: str | Path) -> Path:
    """Resolve checkpoint file from a direct file or directory (`pytorch_model_0.bin` or DeepSpeed `.pt`)."""
    p = Path(ckpt)
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    candidates = (
        p / "pytorch_model_0.bin",
        p / "pytorch_model" / "mp_rank_00_model_states.pt",
        p / "mp_rank_00_model_states.pt",
        p / "model.pt",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No checkpoint weights found in {p}; tried {[str(c) for c in candidates]}")


def load_model_config(config_path: str | Path | None, ckpt_path: str | Path) -> dict[str, Any]:
    """Load model config from JSON or YAML (falls back to `<ckpt_dir>/config.json` when omitted)."""
    if config_path is None:
        p = Path(ckpt_path)
        ckpt_dir = p if p.is_dir() else p.parent
        candidates = (ckpt_dir / "config.json", ckpt_dir.parent / "config.json")
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"No --config passed and no config.json found near {ckpt_path}; checked {[str(c) for c in candidates]}"
            )
        cfg_file = found
    else:
        cfg_file = Path(config_path)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")

    raw_text = cfg_file.read_text(encoding="utf-8")
    if cfg_file.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        import yaml

        data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Config {cfg_file} did not decode to a mapping")
    return data


def extract_stereo_images(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(left_rgb, right_rgb)` uint8 HWC arrays from an observation dict."""
    left_val = next((obs[k] for k in LEFT_IMAGE_CANDIDATES if k in obs and obs[k] is not None), None)
    right_val = next((obs[k] for k in RIGHT_IMAGE_CANDIDATES if k in obs and obs[k] is not None), None)
    if left_val is None or right_val is None:
        present = sorted(k for k in obs if "image" in str(k) or "cam" in str(k) or "head" in str(k))
        raise KeyError(
            f"Stereo observation requires left ({LEFT_IMAGE_CANDIDATES[:3]}) and right "
            f"({RIGHT_IMAGE_CANDIDATES[:3]}) images; got keys {present}"
        )
    return decode_frame(left_val), decode_frame(right_val)


def prompt_t5_key(prompt: str) -> str:
    """SHA-1 disk cache key matching `g1d_dex_dataset.py::_get_t5_embedding`."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def validate_t5_embedding(emb: Any, *, source: str = "t5") -> Any:
    """Validate T5 embedding shape `[<=512, 4096]` and finiteness (matches `g1d_dex_dataset.py`)."""
    if (
        getattr(emb, "ndim", None) != 2
        or int(emb.shape[1]) != T5_HIDDEN_DIM
        or int(emb.shape[0]) == 0
        or int(emb.shape[0]) > T5_MAX_TOKENS
    ):
        raise ValueError(
            f"Bad T5 embedding shape {tuple(getattr(emb, 'shape', ()))} from {source}; "
            f"expected (1..{T5_MAX_TOKENS}, {T5_HIDDEN_DIM})"
        )
    if hasattr(emb, "isfinite"):
        ok = bool(emb.isfinite().all())
    else:
        ok = bool(np.isfinite(np.asarray(emb)).all())
    if not ok:
        raise ValueError(f"T5 embedding from {source} contains non-finite values")
    return emb


def _wan_weights_freed(model: Any) -> bool:
    """Return True if `FastEwam(..., free_original=True)` already emptied any WAN projection weight."""
    blocks = getattr(getattr(getattr(model, "video_model", None), "wan_model", None), "blocks", None) or ()
    for blk in blocks:
        q = getattr(getattr(blk, "self_attn", None), "q", None)
        w = getattr(q, "weight", None)
        if w is not None and int(w.numel()) == 0:
            return True
    return False


def _bound_ctx_cache(fast_runner: Any, prompt: str, max_entries: int) -> None:
    """Cap GPU-resident T5 cross-attention KV cache size on `FastEwam` to prevent multi-prompt OOM."""
    cache = getattr(fast_runner, "_ctx_cache", None)
    if not isinstance(cache, dict) or max_entries <= 0:
        return
    if prompt in cache:
        return
    while len(cache) >= max_entries:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)


class EwamDex61Policy:
    """61-D head-stereo EWAM policy backed by `models.ewam.Ewam` (+ optional `FastEwam`)."""

    def __init__(
        self,
        *,
        ckpt: str | Path,
        ewam_code: str | Path,
        wan: str | Path,
        vlm: str | Path,
        norm_stats: str | Path | None = None,
        config: str | Path | None = None,
        t5_cache: str | Path | None = None,
        device: str = "cuda:0",
        horizon: int = DEFAULT_HORIZON,
        steps: int = 0,
        fast: bool = True,
        fp8: bool = False,
        use_cuda_graph: bool = True,
        compile_mot: bool = False,
        max_vlm_len: int = DEFAULT_MAX_VLM_LEN,
        max_ctx_cache: int = DEFAULT_MAX_CTX_CACHE,
        std_floor: float = DEFAULT_STD_FLOOR,
        clip_norm_state: float = 0.0,
        include_current_state: bool = True,
        t5_device: str = "cpu",
        allow_partial_ckpt: bool = False,
        skip_ckpt: bool = False,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        self.ewam_code = Path(ewam_code).resolve()
        if not self.ewam_code.is_dir():
            raise FileNotFoundError(f"EWAM code dir not found: {self.ewam_code}")
        if str(self.ewam_code) not in sys.path:
            sys.path.insert(0, str(self.ewam_code))

        from models.ewam import Ewam, EwamConfig

        from utils.vlm_utils import preprocess_vlm_messages

        self._torch = torch
        self.preprocess_vlm = preprocess_vlm_messages
        self.device = str(device)
        self.clip_norm_state = float(clip_norm_state)
        self.include_current_state = bool(include_current_state)
        self.wan_dir = Path(wan)
        self.vlm_dir = Path(vlm)
        self.t5_cache = Path(t5_cache) if t5_cache else None
        if self.t5_cache is not None and not self.t5_cache.is_dir():
            self.t5_cache.mkdir(parents=True, exist_ok=True)
        self.t5_device = str(t5_device)
        self.max_vlm_len = int(max_vlm_len)
        self.max_ctx_cache = int(max_ctx_cache)
        self._t5_enc = None
        self._t5_mem: dict[str, Any] = {}
        self._lock = threading.Lock()

        cfg = load_model_config(config, ckpt)
        common = cfg["common"]
        model_cfg = cfg["model"]
        qwen_cfg = model_cfg.get("qwen3_expert") or cfg["qwen3_expert"]
        act_cfg = model_cfg.get("action_expert") or cfg["action_expert"]
        loss_cfg = model_cfg.get("loss_weights") or {}
        infer_cfg = model_cfg.get("inference") or {}

        self.state_dim = int(common["state_dim"])
        self.action_dim = int(common["action_dim"])
        if self.state_dim != G1D_STATE_DIM or self.action_dim != G1D_ACTION_DIM:
            raise ValueError(f"Expected 61-D config, got state_dim={self.state_dim}, action_dim={self.action_dim}")

        self.video_hw = (int(common["video_height"]), int(common["video_width"]))
        self.downsample_rate = int(common["global_downsample_rate"])
        self.chunk_size = int(
            common.get("action_chunk_size") or (common["num_video_frames"] * common["video_action_freq_ratio"])
        )
        max_horizon = self.chunk_size * self.downsample_rate
        self.horizon = min(int(horizon), max_horizon) if horizon > 0 else max_horizon
        self.steps = int(steps) if int(steps) > 0 else int(infer_cfg.get("num_inference_timesteps", DEFAULT_STEPS))

        stats_file = (
            Path(norm_stats) if norm_stats else (self.ewam_code / "data/ofw_g1d_dex/g1d_sharpa_wave_norm_stats.json")
        )
        self.norm_stats_path = str(stats_file)
        self.action_norm, self.state_norm = load_norm_stats(
            stats_file, expected_dim=self.action_dim, std_floor=std_floor
        )
        log.info(
            "Loaded norm stats from %s (state_std min=%.5f, action_std min=%.5f)",
            stats_file,
            float(self.state_norm.std.min()),
            float(self.action_norm.std.min()),
        )

        ewam_cfg = EwamConfig(
            wan_checkpoint_path=str(self.wan_dir),
            vae_path=str(self.wan_dir / "Wan2.2_VAE.pth"),
            wan_config_path=str(self.wan_dir),
            vlm_checkpoint_path=str(self.vlm_dir),
            video_precision=str((model_cfg.get("wan") or {}).get("precision", "bfloat16")),
            action_state_dim=self.state_dim,
            action_dim=self.action_dim,
            action_expert_dim=int(act_cfg["hidden_size"]),
            action_expert_ffn_dim_multiplier=int(act_cfg["ffn_dim_multiplier"]),
            action_expert_norm_eps=float(act_cfg["norm_eps"]),
            vlm_dim=int(qwen_cfg["vlm_dim"]),
            qwen3_expert_head_dim=int(qwen_cfg["head_dim"]),
            qwen3_expert_num_heads=int(qwen_cfg["num_heads"]),
            qwen3_expert_num_layers=int(qwen_cfg["num_layers"]),
            qwen3_expert_norm_eps=float(qwen_cfg["norm_eps"]),
            global_downsample_rate=self.downsample_rate,
            video_action_freq_ratio=int(common["video_action_freq_ratio"]),
            num_video_frames=int(common["num_video_frames"]),
            video_height=self.video_hw[0],
            video_width=self.video_hw[1],
            batch_size=1,
            video_loss_weight=float(loss_cfg.get("video_loss_weight", 1.0)),
            action_loss_weight=float(loss_cfg.get("action_loss_weight", 1.0)),
            training_mode=str(model_cfg.get("training_mode", "finetune")),
            load_pretrained_backbones=False,
            vlm_frozen=bool((model_cfg.get("vlm") or {}).get("frozen", False)),
            wan_frozen=bool(model_cfg.get("wan_frozen", False)),
        )

        t0 = time.monotonic()
        self.model = Ewam(ewam_cfg)
        ckpt_file = resolve_checkpoint_file(ckpt)
        self.ckpt_file = str(ckpt_file)
        if skip_ckpt or os.environ.get("EWAM_SKIP_CKPT"):
            log.warning("Skipping checkpoint weights load (%s)", ckpt_file)
        else:
            log.info("Loading checkpoint %s ...", ckpt_file)
            sd_raw = torch.load(ckpt_file, map_location="cpu", mmap=True, weights_only=False)
            sd = sd_raw["module"] if isinstance(sd_raw, dict) and isinstance(sd_raw.get("module"), dict) else sd_raw
            res = self.model.load_state_dict(sd, strict=False)
            del sd, sd_raw
            log.info(
                "Loaded %s: missing=%d unexpected=%d",
                ckpt_file,
                len(res.missing_keys),
                len(res.unexpected_keys),
            )
            if (res.missing_keys or res.unexpected_keys) and not allow_partial_ckpt:
                raise RuntimeError(
                    f"Checkpoint/model mismatch for {ckpt_file}: "
                    f"missing={res.missing_keys[:5]} unexpected={res.unexpected_keys[:5]}"
                )

        self.model = self.model.to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(self.vlm_dir), trust_remote_code=True)

        self.fast = None
        self.fast_enabled = False
        if fast and self.device.startswith("cuda"):
            try:
                from inference.fast_ewam import FastEwam

                self.fast = FastEwam(
                    self.model,
                    num_steps=self.steps,
                    use_graph=bool(use_cuda_graph),
                    fp8=bool(fp8),
                    compile=bool(compile_mot),
                    max_vlm_len=self.max_vlm_len,
                    free_original=True,
                )
                self.fast_enabled = True
                log.info(
                    "FastEwam enabled (steps=%d, graph=%s, compile=%s, fp8=%s, max_vlm_len=%d)",
                    self.steps,
                    use_cuda_graph,
                    compile_mot,
                    fp8,
                    self.max_vlm_len,
                )
            except Exception as exc:
                if _wan_weights_freed(self.model):
                    raise RuntimeError(
                        f"FastEwam init failed after freeing original WAN weights ({exc}); "
                        "re-launch with --no-fast to run Ewam.inference_step directly"
                    ) from exc
                log.warning("FastEwam init failed (%s); falling back to Ewam.inference_step(skip_decode=True)", exc)
                self.fast = None
                self.fast_enabled = False

        vram_gb = (
            torch.cuda.memory_allocated(self.device) / 1e9
            if torch.cuda.is_available() and self.device.startswith("cuda")
            else 0.0
        )
        log.info(
            "EwamDex61Policy ready in %.1fs | video_hw=%s chunk=%d stride=%d horizon=%d steps=%d fast=%s vram=%.2f GB",
            time.monotonic() - t0,
            self.video_hw,
            self.chunk_size,
            self.downsample_rate,
            self.horizon,
            self.steps,
            self.fast_enabled,
            vram_gb,
        )

    def _get_t5(self, prompt: str):
        torch = self._torch
        cached = self._t5_mem.get(prompt)
        if cached is not None:
            return cached

        key = prompt_t5_key(prompt)
        cache_file = (self.t5_cache / f"{key}.pt") if self.t5_cache is not None else None
        if cache_file is not None and cache_file.is_file():
            emb = validate_t5_embedding(
                torch.load(cache_file, map_location="cpu", weights_only=True).float(),
                source=str(cache_file),
            )
            self._t5_mem[prompt] = emb
            return emb

        if self._t5_enc is None:
            t5_weights = self.wan_dir / "models_t5_umt5-xxl-enc-bf16.pth"
            t5_tok = self.wan_dir / "google" / "umt5-xxl"
            if not t5_weights.is_file():
                raise FileNotFoundError(
                    f"Prompt {prompt!r} (sha1={key}) not in t5_cache={self.t5_cache} "
                    f"and missing UMT5 weights {t5_weights}"
                )
            from wan.modules.t5 import T5EncoderModel

            log.info("Loading UMT5-XXL on %s for uncached prompt ...", self.t5_device)
            self._t5_enc = T5EncoderModel(
                text_len=512,
                dtype=torch.bfloat16,
                device=self.t5_device,
                checkpoint_path=str(t5_weights),
                tokenizer_path=str(t5_tok),
            )

        t0 = time.monotonic()
        with torch.no_grad():
            out = self._t5_enc([prompt], self.t5_device)
        emb = out[0] if isinstance(out, list) else out.squeeze(0)
        if emb.ndim == 3 and emb.shape[0] == 1:
            emb = emb.squeeze(0)
        emb_bf16 = emb[:512].detach().to("cpu", dtype=torch.bfloat16)
        if cache_file is not None:
            try:
                tmp = cache_file.parent / f".tmp_{key}_{os.getpid()}.pt"
                torch.save(emb_bf16, tmp)
                os.replace(tmp, cache_file)
            except OSError as exc:
                log.warning("Could not persist T5 cache %s: %s", cache_file, exc)
        emb_fp32 = validate_t5_embedding(emb_bf16.float(), source=f"umt5:{key[:10]}")
        self._t5_mem[prompt] = emb_fp32
        log.info("Encoded T5 prompt in %.2fs (sha1=%s): %r", time.monotonic() - t0, key[:10], prompt[:80])
        return emb_fp32

    def predict(self, obs: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
        """Run one forward chunk prediction; returns `(actions[horizon, 61], timings_ms)`."""
        torch = self._torch
        t_total = time.monotonic()
        if STATE_KEY not in obs:
            raise KeyError(f"Missing required observation key {STATE_KEY!r}")
        raw_state = np.asarray(obs[STATE_KEY], dtype=np.float32).reshape(-1)
        if raw_state.shape != (self.state_dim,):
            raise ValueError(f"Expected state shape ({self.state_dim},), got {raw_state.shape}")
        if not np.isfinite(raw_state).all():
            raise ValueError("Input observation/state contains NaN or Inf")

        prompt = str(obs.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Observation missing non-empty 'prompt'")

        t0 = time.monotonic()
        left_rgb, right_rgb = extract_stereo_images(obs)
        canvas = stitch_stereo_horizontal(left_rgb, right_rgb, self.video_hw)
        stitch_ms = (time.monotonic() - t0) * 1000.0

        norm_state = self.state_norm.normalize(raw_state, clip=self.clip_norm_state)
        state_t = torch.from_numpy(norm_state).unsqueeze(0)
        seed = obs.get("seed")

        with self._lock, torch.no_grad():
            t_t5 = time.monotonic()
            emb = self._get_t5(prompt)
            t5_ms = (time.monotonic() - t_t5) * 1000.0

            t_denoise = time.monotonic()
            first = torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            vlm = self.preprocess_vlm(prompt, Image.fromarray(canvas), self.processor)
            vlm_dev = {k: v.to(self.device) for k, v in vlm.items() if isinstance(v, torch.Tensor) and k != "labels"}
            if self.fast is not None:
                _bound_ctx_cache(self.fast, prompt, self.max_ctx_cache)
                prep = self.fast.prepare(first, state_t, emb, vlm_dev, ctx_key=prompt)
                gen = None
                if seed is not None:
                    gen = torch.Generator(device=self.device).manual_seed(int(seed))
                noise = self.fast.noise(prep["cond"], generator=gen) if gen is not None else None
                act_norm = self.fast.run(prep, noise=noise)
            else:
                if seed is not None:
                    torch.manual_seed(int(seed))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                    _, act_norm = self.model.inference_step(
                        first_frame=first.to(self.device),
                        state=state_t.to(self.device),
                        num_inference_steps=self.steps,
                        language_embeddings=[emb.to(self.device)],
                        vlm_inputs=vlm_dev,
                        skip_decode=True,
                    )
            if torch.cuda.is_available() and self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)
            denoise_ms = (time.monotonic() - t_denoise) * 1000.0

        raw_chunk = self.action_norm.denormalize(act_norm[0].float().cpu().numpy())
        actions = upsample_action_chunk(
            raw_state,
            raw_chunk,
            downsample_rate=self.downsample_rate,
            horizon=self.horizon,
            include_current_state=self.include_current_state,
        )
        timings = {
            "infer_ms": (time.monotonic() - t_total) * 1000.0,
            "stitch_ms": stitch_ms,
            "t5_ms": t5_ms,
            "denoise_ms": denoise_ms,
        }
        return actions, timings

    def metadata(self) -> dict[str, Any]:
        return {
            "policy": "EWAM_G1D_Dex61_Stereo",
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "action_space": "g1d61",
            "state_keys": list(STATE_KEYS_61D),
            "cameras": ["head_left", "head_right"],
            "video_hw": list(self.video_hw),
            "chunk_size": self.chunk_size,
            "global_downsample_rate": self.downsample_rate,
            "action_horizon": self.horizon,
            "control_hz": 30.0,
            "n_obs_steps": 1,
            "fast_path": self.fast_enabled,
            "norm_stats": self.norm_stats_path,
            "ckpt": self.ckpt_file,
        }


async def serve(policy: Any, host: str, port: int, *, ready_event: asyncio.Event | None = None) -> None:
    """Start openpi-style msgpack WebSocket + `/healthz` server."""
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames

    packb, unpackb = codec()
    meta = policy.metadata()

    async def handler(ws):
        await ws.send(packb(meta))
        while True:
            try:
                raw_msg = await ws.recv()
                obs = unpackb(raw_msg)
                out = await asyncio.to_thread(policy.predict, obs)
                if isinstance(out, tuple):
                    actions, timings = out
                else:
                    actions, timings = out, {}
                actions = np.ascontiguousarray(actions, dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] != G1D_ACTION_DIM or not np.isfinite(actions).all():
                    raise ValueError(
                        f"Invalid predicted actions shape={actions.shape} finite={np.isfinite(actions).all()}"
                    )
                infer_ms = float(timings.get("infer_ms", 0.0))
                log.info(
                    "infer %.1f ms (denoise %.1f ms), chunk %s",
                    infer_ms,
                    float(timings.get("denoise_ms", 0.0)),
                    actions.shape,
                )
                await ws.send(packb({"actions": actions, "server_timing": timings}))
            except websockets.ConnectionClosed:
                break
            except Exception:
                tb = traceback.format_exc()
                log.error("Prediction error:\n%s", tb)
                try:
                    await ws.send(tb)
                    await ws.close(code=websockets.frames.CloseCode.INTERNAL_ERROR)
                except Exception:
                    pass
                break

    def health(conn, request):
        if request.path == "/healthz":
            return conn.respond(http.HTTPStatus.OK, "OK\n")
        return None

    async with ws_server.serve(
        handler,
        host,
        port,
        compression=None,
        max_size=None,
        ping_interval=None,
        process_request=health,
    ) as srv:
        sock = next(iter(srv.sockets))
        bound_host, bound_port = sock.getsockname()[:2]
        log.info(
            "serving 61-D stereo EWAM on ws://%s:%d (horizon=%s)",
            bound_host,
            bound_port,
            meta.get("action_horizon"),
        )
        if ready_event is not None:
            ready_event.set()
        await srv.serve_forever()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--ckpt",
        required=True,
        help="Checkpoint dir or weight file (pytorch_model_0.bin / mp_rank_00_model_states.pt)",
    )
    p.add_argument(
        "--ewam-code",
        required=True,
        help="Unpacked EWAM-Tac codebase root (containing models/, inference/, wan/)",
    )
    p.add_argument("--config", default=None, help="Model config JSON/YAML (default: <ckpt>/config.json)")
    p.add_argument(
        "--norm-stats",
        default=None,
        help="61-D norm stats JSON (override for Stage-2 beverage checkpoints!)",
    )
    p.add_argument("--wan", default="")
    p.add_argument("--vlm", default="")
    p.add_argument("--t5-cache", default=None, help="Disk cache dir for sha1(prompt).pt UMT5 embeddings")
    p.add_argument(
        "--t5-device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="Device for on-the-fly UMT5 cache misses",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help="Control steps returned per chunk (max chunk*stride=48)",
    )
    p.add_argument("--steps", type=int, default=0, help="Flow-matching denoising steps; 0 = config (10)")
    p.add_argument("--fast", action=argparse.BooleanOptionalAction, default=os.environ.get("EWAM_FAST", "1") != "0")
    p.add_argument("--fp8", action="store_true", help="Enable FP8 Wan GEMMs in FastEwam")
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on FastEwam layer_fn")
    p.add_argument("--max-vlm-len", type=int, default=DEFAULT_MAX_VLM_LEN, help="FastEwam fixed VLM KV buffer length")
    p.add_argument("--max-ctx-cache", type=int, default=DEFAULT_MAX_CTX_CACHE, help="Max GPU-cached T5 prompt KV sets")
    p.add_argument("--std-floor", type=float, default=DEFAULT_STD_FLOOR)
    p.add_argument(
        "--clip-norm-state",
        type=float,
        default=0.0,
        help="Optional symmetric clip on normalized state (0=off)",
    )
    p.add_argument("--no-state-anchor", action="store_true", help="Upsample without anchoring t=0 to current state")
    p.add_argument("--allow-partial-ckpt", action="store_true")
    p.add_argument("--warmup", action="store_true", help="Run 2 dummy inference calls before opening WebSocket")
    p.add_argument(
        "--warmup-prompt",
        default=(
            "Pick up a tall slim green Sprite can with the Chinese logo from the three columns "
            "of beverages on the table without touching any other drinks."
        ),
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    policy = EwamDex61Policy(
        ckpt=args.ckpt,
        ewam_code=args.ewam_code,
        wan=args.wan,
        vlm=args.vlm,
        norm_stats=args.norm_stats,
        config=args.config,
        t5_cache=args.t5_cache,
        device=args.device,
        horizon=args.horizon,
        steps=args.steps,
        fast=args.fast,
        fp8=args.fp8,
        use_cuda_graph=args.cuda_graph,
        compile_mot=args.compile,
        max_vlm_len=args.max_vlm_len,
        max_ctx_cache=args.max_ctx_cache,
        std_floor=args.std_floor,
        clip_norm_state=args.clip_norm_state,
        include_current_state=not args.no_state_anchor,
        t5_device=args.t5_device,
        allow_partial_ckpt=args.allow_partial_ckpt,
    )
    if args.warmup:
        dummy = {
            STATE_KEY: policy.state_norm.mean.copy(),
            "observation/images/head_left": np.zeros((480, 640, 3), dtype=np.uint8),
            "observation/images/head_right": np.zeros((480, 640, 3), dtype=np.uint8),
            "prompt": args.warmup_prompt,
            "seed": 0,
        }
        for i in range(2):
            actions, timings = policy.predict(dummy)
            log.info(
                "warmup %d/2: %.1f ms, shape=%s, finite=%s",
                i + 1,
                timings["infer_ms"],
                actions.shape,
                bool(np.isfinite(actions).all()),
            )
    asyncio.run(serve(policy, args.host, args.port))


if __name__ == "__main__":
    main()
