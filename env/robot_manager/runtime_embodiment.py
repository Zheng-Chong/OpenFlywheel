"""Runtime resolver for non-code-deploy Slurm embodiment revisions and opt-in overlays.

Pure Python (stdlib only) so CPU tests, MuJoCo, Isaac Sim, and utility scripts can all resolve
embodiment directories without requiring Isaac Sim or code deployments.

Environment variables:
    OFW_EMBODIMENTS_DIR  Root of shared Slurm embodiments (default `/tmp/openflywheel/embodiments`).
    OFW_ROBOT_OVERLAY    Opt-in per-job overlay list (comma-separated), e.g.:
                           g1d_sharpa_wave_w01_se@draft
                           g1d_hw_hand@r0002
                           g1d_hw_hand=/tmp/openflywheel/embodiments/g1d_hw_hand/revisions/r0002

Isolation rules:
  1. Existing in-code embodiments (in `ROBOT_CLASS_REGISTRY`) NEVER change unless explicitly named
     in `OFW_ROBOT_OVERLAY`.
  2. Non-code embodiments resolve `OFW_ROBOT_OVERLAY` first, else `<OFW_EMBODIMENTS_DIR>/<id>/channels/active`.
     Unpromoted `draft` revisions are NEVER loaded implicitly without an explicit `@draft` / `@rNNNN` overlay.
  3. Channel symlinks (`active`/`draft`) are resolved with `Path.resolve()` to immutable `revisions/rNNNN`
     directories so subsequent builds/promotions never mutate an already-running simulation process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from env.robot_manager.registry import ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY

DEFAULT_EMBODIMENTS_DIR = Path("/tmp/openflywheel/embodiments")
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_REV_RE = re.compile(r"^r\d{4,}$")
_CHANNELS = ("active", "draft")


def embodiments_root() -> Path:
    return Path(os.environ.get("OFW_EMBODIMENTS_DIR") or DEFAULT_EMBODIMENTS_DIR)


def parse_overlay_env(raw: str | None = None) -> dict[str, tuple[str, str]]:
    """Parse `OFW_ROBOT_OVERLAY` into `{robot_name: (kind, target)}` where kind is `'ref'` or `'path'`."""
    text = os.environ.get("OFW_ROBOT_OVERLAY", "") if raw is None else raw
    overlays: dict[str, tuple[str, str]] = {}
    for token in re.split(r"[,;\s]+", text.strip()):
        if not token:
            continue
        if "=" in token:
            name, path_str = token.split("=", 1)
            name, path_str = name.strip(), path_str.strip()
            if not _ID_RE.fullmatch(name) or not path_str:
                raise ValueError(f"Invalid OFW_ROBOT_OVERLAY entry {token!r}; expected <id>=<dir>")
            overlays[name] = ("path", path_str)
        elif "@" in token:
            name, ref = token.split("@", 1)
            name, ref = name.strip(), ref.strip()
            if not _ID_RE.fullmatch(name) or not (ref in _CHANNELS or _REV_RE.fullmatch(ref)):
                raise ValueError(f"Invalid OFW_ROBOT_OVERLAY entry {token!r}; expected <id>@active|draft|rNNNN")
            overlays[name] = ("ref", ref)
        else:
            raise ValueError(
                f"Invalid OFW_ROBOT_OVERLAY entry {token!r}; expected <id>@active|draft|rNNNN or <id>=<dir>"
            )
    return overlays


def _resolve_ref_dir(root: Path, robot_name: str, ref: str) -> Path:
    emb_dir = root / robot_name
    if ref in _CHANNELS:
        link = emb_dir / "channels" / ref
        if not link.exists() and not link.is_symlink():
            raise FileNotFoundError(f"Overlay {robot_name}@{ref}: channel symlink missing at {link}")
        resolved = link.resolve()
    else:
        resolved = (emb_dir / "revisions" / ref).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Overlay {robot_name}@{ref}: revision directory missing at {resolved}")
    return resolved


def resolve_overlay_dir(
    robot_name: str,
    *,
    overlay_env: str | None = None,
    root: Path | None = None,
) -> Path | None:
    """Return pinned revision dir if `robot_name` should load from Slurm embodiments, else None."""
    if not robot_name or not _ID_RE.fullmatch(str(robot_name)):
        return None
    emb_root = embodiments_root() if root is None else Path(root)
    overlays = parse_overlay_env(overlay_env)
    if robot_name in overlays:
        kind, target = overlays[robot_name]
        if kind == "path":
            resolved = Path(target).expanduser().resolve()
            if not resolved.is_dir():
                raise FileNotFoundError(f"Overlay {robot_name}={target}: directory does not exist")
            return resolved
        return _resolve_ref_dir(emb_root, robot_name, target)

    # In-code embodiments stay strictly untouched unless explicitly overlaid above.
    if robot_name in ROBOT_CLASS_REGISTRY or robot_name in ROBOT_CONFIG_REGISTRY:
        return None

    # Brand-new non-code embodiment: load only promoted `channels/active` implicitly.
    emb_dir = emb_root / robot_name
    active = emb_dir / "channels" / "active"
    if active.exists():
        resolved = active.resolve()
        if resolved.is_dir():
            return resolved
    draft = emb_dir / "channels" / "draft"
    if draft.exists() or draft.is_symlink():
        raise ValueError(
            f"非代码本体 {robot_name} 目前仅有 draft 版本、尚未 promote 到 active；"
            f"如需测试请设置 OFW_ROBOT_OVERLAY={robot_name}@draft，或由负责人/管理员执行 ofw-embodiment promote {robot_name} draft"
        )
    return None


def resolve_robot_dir(
    robot_name: str,
    default_robots_path: str | Path,
    *,
    overlay_env: str | None = None,
    root: Path | None = None,
) -> Path:
    """Return the effective robot asset directory (overlay/Slurm revision if active, else default Assets/Robots/<name>)."""
    override = resolve_overlay_dir(robot_name, overlay_env=overlay_env, root=root)
    if override is not None:
        return override
    return Path(default_robots_path) / robot_name


def load_runtime_spec(robot_dir: Path) -> dict:
    spec_path = Path(robot_dir) / "runtime_spec.json"
    if spec_path.is_file():
        return json.loads(spec_path.read_text(encoding="utf-8"))
    contract_path = Path(robot_dir) / "model_contract.json"
    if contract_path.is_file():
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        hands = contract.get("hands") or {}
        ee_dim = [
            len((hands.get("left") or {}).get("joints") or []),
            len((hands.get("right") or {}).get("joints") or []),
        ]
        return {
            "embodiment_id": contract.get("model") or Path(robot_dir).name,
            "revision": contract.get("revision"),
            "robot_class": {"module": "g1d_dexhands", "classes": ["DexHandLeft", "DexHandRight"]},
            "arm_dim": [7, 7],
            "ee_dim": ee_dim,
            "action_dimension": 14 + sum(ee_dim),
            "actuator": {"type": "implicit", "stiffness": 10.0, "damping": 0.5},
        }
    return {}


def resolve_runtime_class_spec(
    robot_name: str,
    *,
    overlay_env: str | None = None,
    root: Path | None = None,
) -> dict[str, object] | None:
    """Return `{'module': ..., 'classes': (...)}` for a non-code Slurm embodiment, or None if not found."""
    rev_dir = resolve_overlay_dir(robot_name, overlay_env=overlay_env, root=root)
    if rev_dir is None:
        return None
    spec = load_runtime_spec(rev_dir)
    rc = spec.get("robot_class") or {}
    module = str(rc.get("module") or "g1d_dexhands")
    classes = tuple(rc.get("classes") or ("DexHandLeft", "DexHandRight"))
    return {"module": module, "classes": classes}


def runtime_action_dim_info(
    robot_name: str,
    *,
    overlay_env: str | None = None,
    root: Path | None = None,
) -> dict[str, list[int]] | None:
    """Return `{'arm_dim': [...], 'ee_dim': [...]}` from a Slurm overlay/non-code embodiment if applicable."""
    rev_dir = resolve_overlay_dir(robot_name, overlay_env=overlay_env, root=root)
    if rev_dir is None:
        return None
    spec = load_runtime_spec(rev_dir)
    if "arm_dim" in spec and "ee_dim" in spec:
        return {"arm_dim": list(spec["arm_dim"]), "ee_dim": list(spec["ee_dim"])}
    return None
