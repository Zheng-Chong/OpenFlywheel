"""Slurm shared-directory embodiment revision store with `owner + sim_admin` ACL enforcement.

Directory layout under `OFW_EMBODIMENTS_DIR` (default `/tmp/openflywheel/embodiments`):

    /tmp/openflywheel/embodiments/
      <embodiment_id>/
        .acl.json               # root-owned ACL synced from platform (owner + sim_admins)
        _blobs/                 # per-embodiment content-addressed read-only mesh blobs (hardlinked by revisions)
          <sha256[:2]>/<sha256>
        workspace/              # owner + sim_admin writable drop-zone (single-hand / dual-hand / full URDF + meshes)
          embodiment.yaml       # optional assembly/mount/actuator config
          urdf/                 # drop URDF + meshes here
        revisions/              # immutable append-only revisions (read-only once built; auto-pruned beyond retention)
          r0001/
            robot.urdf
            meshes/...
            left_robot_config.yml
            right_robot_config.yml
            model_contract.json
            vendor_dynamics.json
            runtime_spec.json
            build_report.json
            sha256.json
        channels/
          draft -> ../revisions/r0002
          active -> ../revisions/r0001
        state/                  # owner + sim_admin writable lock & audit state (emb_dir itself stays root:root 0755)
          .build.lock
          history.jsonl         # append-only audit log of build / promote / rollback actions
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import shutil
import stat
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from scripts.embodiments.assembler import (
    MOUNT_PRESETS,
    assemble_embodiment,
    compute_fk,
    sha256_file,
)

DEFAULT_EMBODIMENTS_DIR = Path("/tmp/openflywheel/embodiments")
EMBODIMENT_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
REVISION_RE = re.compile(r"^r\d{4,}$")
CHANNELS = ("draft", "active")
DEFAULT_KEEP_REVISIONS = 5
DEFAULT_WARN_FILE_MB = 10.0
DEFAULT_MAX_FILE_MB = 30.0
DEFAULT_MAX_REVISION_MB = 300.0
_MB = 1024 * 1024

STARTER_EMBODIMENT_YAML = """# OpenFlywheel Slurm 本体自动拼装配置（可选，所有字段均有合理默认值）
# 把单手 URDF（+ meshes）、左右双侧手 URDF，或已拼好的整机 URDF 放到 workspace/urdf/ 后执行：
#   ofw-embodiment build {embodiment_id}
mode: {mode}              # auto | single_hand | dual_hand | full_robot
preset: {preset}          # generic | wuji | sharpa | sharpa_w01_se | inspire
hand_side: auto           # 单手 URDF 所属侧：auto | left | right
mount_sides: both         # both（单手自动镜像拼装到双臂）| left | right
mount:
  # 相对于 G1-D left_wrist_yaw_link 的安装位姿（单位：米 / 弧度）；右侧自动关于 XZ 平面镜像（y -> -y）
  # 若不填则自动使用上面 preset 的默认腕部外参
  flange_offset_m: 0.0    # 可选：沿腕部 +X 方向的转接法兰净延展（米）
  # flange_stl: urdf/adapter_flange.stl
actuator:
  type: {actuator_type}   # implicit | ideal_pd
  stiffness: {stiffness}
  damping: {damping}
"""


def default_root() -> Path:
    return Path(os.environ.get("OFW_EMBODIMENTS_DIR") or DEFAULT_EMBODIMENTS_DIR)


def validate_embodiment_id(embodiment_id: str) -> str:
    if not isinstance(embodiment_id, str) or not EMBODIMENT_ID_RE.fullmatch(embodiment_id):
        raise ValueError(f"非法本体 ID {embodiment_id!r}：须小写字母开头，仅含小写字母、数字和下划线（≤ 64 字符）")
    return embodiment_id


def current_caller() -> tuple[str, int]:
    """Return the effective OS (username, uid) via geteuid/getpwuid (never trusts spoofable $USER)."""
    uid = os.geteuid()
    try:
        name = pwd.getpwuid(uid).pw_name
    except KeyError:
        name = str(uid)
    return name, uid


def read_acl(emb_dir: Path) -> dict:
    acl_path = emb_dir / ".acl.json"
    if not acl_path.exists() or acl_path.is_symlink() or not acl_path.is_file():
        raise PermissionError(
            f"本体目录 {emb_dir} 缺少权限清单 .acl.json；请先在平台登记本体并等待集群同步（acl-sync），"
            "或由 sim_admin 初始化。"
        )
    try:
        data = json.loads(acl_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PermissionError(f"无法读取权限清单 {acl_path}：{exc}") from exc
    if not isinstance(data, dict):
        raise PermissionError(f"权限清单 {acl_path} 格式无效")
    return data


def check_authorized(
    emb_dir: Path,
    *,
    action: str = "修改",
    caller: str | None = None,
    caller_uid: int | None = None,
) -> dict:
    """Enforce `owner + sim_admin` (plus root) from root-managed `.acl.json` (fail-closed)."""
    eff_name, eff_uid = current_caller()
    user = eff_name if caller is None else caller
    uid = eff_uid if caller_uid is None else caller_uid
    acl = read_acl(emb_dir)
    if uid == 0:
        return acl
    owner = str(acl.get("owner") or "").strip()
    sim_admins = {str(x).strip() for x in (acl.get("sim_admins") or []) if str(x).strip()}
    if (owner and user == owner) or (user in sim_admins):
        return acl
    raise PermissionError(
        f"无权{action}本体 {emb_dir.name}：仅本体负责人 ({owner or '未指定'}) 或仿真平台管理员 (sim_admin) 可执行，"
        f"当前用户为 {user}"
    )


def _atomic_symlink(link_path: Path, target: str) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = link_path.parent / f".{link_path.name}.tmp-{secrets.token_hex(4)}"
    try:
        os.symlink(target, tmp)
        os.replace(tmp, link_path)
    finally:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink(missing_ok=True)


def _freeze_readonly(directory: Path) -> None:
    """Make an immutable revision directory and its files read-only (0555 dirs / 0444 files)."""
    for dirpath, _dirnames, filenames in os.walk(directory, topdown=False):
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            if not fp.is_symlink():
                mode = stat.S_IMODE(fp.stat().st_mode)
                new_mode = mode & ~0o222
                if new_mode != mode:
                    os.chmod(fp, new_mode)
        if not dp.is_symlink():
            mode = stat.S_IMODE(dp.stat().st_mode)
            new_mode = (mode & ~0o222) | 0o555
            if new_mode != mode:
                os.chmod(dp, new_mode)


def _unfreeze_for_cleanup(directory: Path) -> None:
    """Restore write/exec on directories ONLY so `rmtree` unlinks files without mutating hardlinked blobs."""
    if not directory.exists():
        return
    for dirpath, _dirnames, _filenames in os.walk(directory, topdown=True):
        dp = Path(dirpath)
        try:
            os.chmod(dp, 0o755)
        except OSError:
            pass


def _next_revision(emb_dir: Path) -> str:
    """Allocate the next strictly monotonic `rNNNN` across both existing revisions and audit history."""
    revs_dir = emb_dir / "revisions"
    nums = []
    if revs_dir.is_dir():
        for p in revs_dir.iterdir():
            if p.is_dir() and REVISION_RE.fullmatch(p.name):
                nums.append(int(p.name[1:]))
    for entry in read_history(emb_dir):
        rev_name = str(entry.get("revision") or "")
        if REVISION_RE.fullmatch(rev_name):
            nums.append(int(rev_name[1:]))
    return f"r{(max(nums, default=0) + 1):04d}"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def default_keep_revisions() -> int:
    return _env_int("OFW_EMBODIMENT_KEEP_REVISIONS", DEFAULT_KEEP_REVISIONS)


def _check_revision_size(
    rev_dir: Path,
    *,
    max_file_mb: float | None = None,
    max_revision_mb: float | None = None,
    allow_large: bool = False,
) -> dict:
    """Validate single-file and total revision byte budgets before committing a build."""
    file_limit_mb = (
        _env_float("OFW_EMBODIMENT_MAX_FILE_MB", DEFAULT_MAX_FILE_MB) if max_file_mb is None else float(max_file_mb)
    )
    rev_limit_mb = (
        _env_float("OFW_EMBODIMENT_MAX_REV_MB", DEFAULT_MAX_REVISION_MB)
        if max_revision_mb is None
        else float(max_revision_mb)
    )
    file_limit_bytes = int(file_limit_mb * _MB)
    rev_limit_bytes = int(rev_limit_mb * _MB)
    warn_file_bytes = int(DEFAULT_WARN_FILE_MB * _MB)

    total_bytes = 0
    largest_file = ""
    largest_bytes = 0
    oversized_files: list[tuple[str, int]] = []
    warnings: list[str] = []

    for dirpath, _dirnames, filenames in os.walk(rev_dir):
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            sz = fp.stat().st_size
            rel = fp.relative_to(rev_dir).as_posix()
            total_bytes += sz
            if sz > largest_bytes:
                largest_bytes = sz
                largest_file = rel
            if sz > file_limit_bytes:
                oversized_files.append((rel, sz))
            elif sz > warn_file_bytes:
                warnings.append(
                    f"大文件提示：{rel} ({sz / _MB:.1f} MiB > {DEFAULT_WARN_FILE_MB:.0f} MiB)，"
                    "建议抽面简化以节省 /shared 空间"
                )

    if not allow_large:
        if oversized_files:
            top = ", ".join(f"{r} ({s / _MB:.1f} MiB)" for r, s in sorted(oversized_files, key=lambda x: -x[1])[:3])
            raise ValueError(
                f"构建体积超限：存在超过单文件上限 ({file_limit_mb:.0f} MiB) 的网格文件：{top}。"
                "请先对高精 CAD STL/OBJ 抽面简化，或确认必要时附加 --allow-large"
            )
        if total_bytes > rev_limit_bytes:
            raise ValueError(
                f"构建体积超限：单版本总大小 {total_bytes / _MB:.1f} MiB 超过上限 {rev_limit_mb:.0f} MiB"
                f"（最大文件 {largest_file} {largest_bytes / _MB:.1f} MiB）。"
                "请精简网格面数，或确认必要时附加 --allow-large"
            )
    return {
        "total_bytes": total_bytes,
        "largest_file": largest_file,
        "largest_bytes": largest_bytes,
        "warnings": warnings,
    }


def _dedup_revision_with_blobs(emb_dir: Path, rev_dir: Path) -> dict:
    """Content-address deduplicate `rev_dir/meshes/*` into `emb_dir/_blobs/<sha[:2]>/<sha>` via read-only hardlinks.

    Gracefully falls back to keeping standalone files on EPERM/EXDEV/EMLINK (e.g. `fs.protected_hardlinks=1`
    when `sim_admin` builds over blobs created by `owner`).
    """
    meshes_dir = rev_dir / "meshes"
    stats = {"dedup_files": 0, "dedup_saved_bytes": 0, "new_blobs": 0, "fallback_files": 0}
    if not meshes_dir.is_dir():
        return stats

    manifest: dict[str, str] = {}
    manifest_path = rev_dir / "sha256.json"
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                manifest = raw
        except (OSError, ValueError):
            manifest = {}

    blobs_root = emb_dir / "_blobs"
    try:
        if not blobs_root.is_dir():
            blobs_root.mkdir(parents=True, exist_ok=True)
            _chmod_best_effort(blobs_root, 0o2775)
    except OSError:
        return stats

    for dirpath, _dirnames, filenames in os.walk(meshes_dir):
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(rev_dir).as_posix()
            digest = manifest.get(rel) or sha256_file(fp)
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                continue
            shard_dir = blobs_root / digest[:2]
            blob_path = shard_dir / digest
            fp_size = fp.stat().st_size

            if blob_path.is_file() and not blob_path.is_symlink():
                try:
                    bst = blob_path.stat()
                    if bst.st_size != fp_size:
                        stats["fallback_files"] += 1
                        continue
                    tmp_link = fp.with_name(f".{fp.name}.link-{secrets.token_hex(4)}")
                    try:
                        os.link(blob_path, tmp_link)
                        os.replace(tmp_link, fp)
                        stats["dedup_files"] += 1
                        stats["dedup_saved_bytes"] += fp_size
                    finally:
                        if tmp_link.exists() or tmp_link.is_symlink():
                            tmp_link.unlink(missing_ok=True)
                except OSError:
                    stats["fallback_files"] += 1
            else:
                try:
                    if not shard_dir.is_dir():
                        shard_dir.mkdir(parents=True, exist_ok=True)
                        _chmod_best_effort(shard_dir, 0o2775)
                    # Freeze the file read-only before linking into `_blobs` so shared inodes stay immutable.
                    mode = stat.S_IMODE(fp.stat().st_mode)
                    if mode & 0o222:
                        os.chmod(fp, mode & ~0o222)
                    tmp_blob = shard_dir / f".{digest}.tmp-{secrets.token_hex(4)}"
                    try:
                        os.link(fp, tmp_blob)
                        os.replace(tmp_blob, blob_path)
                        stats["new_blobs"] += 1
                    finally:
                        if tmp_blob.exists() or tmp_blob.is_symlink():
                            tmp_blob.unlink(missing_ok=True)
                except OSError:
                    stats["fallback_files"] += 1
    return stats


def _gc_orphan_blobs(emb_dir: Path, *, dry_run: bool = False) -> dict:
    """Remove `_blobs` entries whose hardlink count dropped to 1 (no live revision references them)."""
    blobs_root = emb_dir / "_blobs"
    removed = 0
    reclaimed = 0
    skipped = 0
    if not blobs_root.is_dir():
        return {"blobs_removed": 0, "blobs_reclaimed_bytes": 0, "blobs_skipped": 0}
    for shard in sorted(blobs_root.iterdir()):
        if not shard.is_dir() or shard.is_symlink():
            continue
        for blob in sorted(shard.iterdir()):
            if blob.is_symlink() or not blob.is_file():
                continue
            try:
                st = blob.stat()
            except OSError:
                continue
            if st.st_nlink <= 1:
                if dry_run:
                    removed += 1
                    reclaimed += st.st_size
                else:
                    try:
                        blob.unlink()
                        removed += 1
                        reclaimed += st.st_size
                    except OSError:
                        skipped += 1
        if not dry_run:
            try:
                if not any(shard.iterdir()):
                    shard.rmdir()
            except OSError:
                pass
    return {"blobs_removed": removed, "blobs_reclaimed_bytes": reclaimed, "blobs_skipped": skipped}


def _embodiment_storage_stats(emb_dir: Path) -> dict:
    """Measure unique physical disk usage (hardlink-deduplicated by dev+ino) vs logical revision bytes."""
    seen_all: set[tuple[int, int]] = set()
    seen_revs: set[tuple[int, int]] = set()
    disk_bytes = 0
    revisions_unique_bytes = 0
    revisions_logical_bytes = 0
    workspace_bytes = 0
    blob_count = 0

    def _walk_dir(
        root: Path, *, is_revisions: bool = False, is_workspace: bool = False, is_blobs: bool = False
    ) -> None:
        nonlocal disk_bytes, revisions_unique_bytes, revisions_logical_bytes, workspace_bytes, blob_count
        if not root.is_dir() or root.is_symlink():
            return
        for dirpath, _dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            for fn in filenames:
                fp = dp / fn
                if fp.is_symlink():
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                key = (st.st_dev, st.st_ino)
                if key not in seen_all:
                    seen_all.add(key)
                    disk_bytes += st.st_size
                if is_revisions:
                    revisions_logical_bytes += st.st_size
                    if key not in seen_revs:
                        seen_revs.add(key)
                        revisions_unique_bytes += st.st_size
                elif is_workspace:
                    workspace_bytes += st.st_size
                elif is_blobs:
                    blob_count += 1

    _walk_dir(emb_dir / "revisions", is_revisions=True)
    _walk_dir(emb_dir / "_blobs", is_blobs=True)
    _walk_dir(emb_dir / "workspace", is_workspace=True)
    _walk_dir(emb_dir / "state")

    return {
        "disk_bytes": disk_bytes,
        "workspace_bytes": workspace_bytes,
        "revisions_logical_bytes": revisions_logical_bytes,
        "revisions_unique_bytes": revisions_unique_bytes,
        "dedup_saved_bytes": max(0, revisions_logical_bytes - revisions_unique_bytes),
        "blob_count": blob_count,
    }


def _protected_revisions(emb_dir: Path, keep: int) -> tuple[set[str], dict[str, str]]:
    """Return `(protected_set, reasons)` for revisions that MUST NOT be pruned."""
    revs_dir = emb_dir / "revisions"
    all_revs: list[str] = []
    if revs_dir.is_dir():
        all_revs = sorted(
            (p.name for p in revs_dir.iterdir() if p.is_dir() and REVISION_RE.fullmatch(p.name)),
            key=lambda r: int(r[1:]),
        )
    reasons: dict[str, str] = {}
    cur_active = _read_channel_rev(emb_dir, "active")
    if cur_active:
        reasons[cur_active] = "active"
    cur_draft = _read_channel_rev(emb_dir, "draft")
    if cur_draft:
        reasons.setdefault(cur_draft, "draft")
    for item in reversed(read_history(emb_dir)):
        if item.get("action") in ("promote", "rollback"):
            prev = item.get("previous_active")
            if prev and prev != cur_active and (revs_dir / prev).is_dir():
                reasons.setdefault(prev, "previous_active")
                break
    if keep > 0:
        for rev in all_revs[-keep:]:
            reasons.setdefault(rev, f"recent-{keep}")
    return set(reasons), reasons


def _prune_locked(
    emb_dir: Path,
    *,
    keep: int,
    dry_run: bool,
    actor: str,
) -> dict:
    """Prune unprotected old revisions and orphan blobs while caller already holds `_lock_file(emb_dir)`."""
    revs_dir = emb_dir / "revisions"
    all_revs = (
        sorted(
            (p.name for p in revs_dir.iterdir() if p.is_dir() and REVISION_RE.fullmatch(p.name)),
            key=lambda r: int(r[1:]),
        )
        if revs_dir.is_dir()
        else []
    )
    protected, reasons = _protected_revisions(emb_dir, keep)
    candidates = [r for r in all_revs if r not in protected]

    before_stats = _embodiment_storage_stats(emb_dir)
    removed: list[str] = []
    skipped_permission: list[str] = []
    for rev in candidates:
        rev_path = revs_dir / rev
        if dry_run:
            removed.append(rev)
            continue
        try:
            _unfreeze_for_cleanup(rev_path)
            shutil.rmtree(rev_path)
            removed.append(rev)
        except PermissionError:
            skipped_permission.append(rev)
        except OSError:
            skipped_permission.append(rev)

    blob_gc = _gc_orphan_blobs(emb_dir, dry_run=dry_run)
    after_stats = before_stats if dry_run else _embodiment_storage_stats(emb_dir)
    reclaimed_bytes = (
        blob_gc["blobs_reclaimed_bytes"] if dry_run else max(0, before_stats["disk_bytes"] - after_stats["disk_bytes"])
    )

    if not dry_run and (removed or blob_gc["blobs_removed"]):
        _append_history(
            emb_dir,
            {
                "action": "prune",
                "by": actor,
                "at": time.time(),
                "keep": keep,
                "removed_revisions": removed,
                "blobs_removed": blob_gc["blobs_removed"],
                "reclaimed_bytes": reclaimed_bytes,
            },
        )
    return {
        "ok": True,
        "embodiment_id": emb_dir.name,
        "dry_run": dry_run,
        "keep": keep,
        "protected": {r: reasons[r] for r in sorted(protected, key=lambda x: int(x[1:])) if r in reasons},
        "removed_revisions": removed,
        "skipped_permission": skipped_permission,
        **blob_gc,
        "reclaimed_bytes": reclaimed_bytes,
        "storage": after_stats,
    }


def _read_channel_rev(emb_dir: Path, channel: str) -> str | None:
    link = emb_dir / "channels" / channel
    if not link.is_symlink() and not link.exists():
        return None
    resolved = link.resolve()
    if resolved.parent == (emb_dir / "revisions").resolve() and REVISION_RE.fullmatch(resolved.name):
        return resolved.name
    return None


def _chmod_best_effort(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _state_dir(emb_dir: Path) -> Path:
    d = emb_dir / "state"
    if not d.is_dir():
        d.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(d, 0o2775)
    return d


def _lock_file(emb_dir: Path):
    """Open and exclusively lock `state/.build.lock` (group-writable 0664 so owner and sim_admin both succeed)."""
    lock_path = _state_dir(emb_dir) / ".build.lock"
    f = lock_path.open("a+", encoding="utf-8")
    _chmod_best_effort(lock_path, 0o664)
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def _append_history(emb_dir: Path, entry: dict) -> None:
    path = _state_dir(emb_dir) / "history.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    _chmod_best_effort(path, 0o664)


def read_history(emb_dir: Path) -> list[dict]:
    path = emb_dir / "state" / "history.jsonl"
    if not path.is_file():
        path = emb_dir / "history.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def resolve_revision_dir(root: Path, embodiment_id: str, ref: str = "active") -> tuple[str, Path]:
    """Resolve `ref` ('active', 'draft', or 'rNNNN') to (revision_id, resolved_dir)."""
    validate_embodiment_id(embodiment_id)
    emb_dir = Path(root) / embodiment_id
    if ref in CHANNELS:
        rev = _read_channel_rev(emb_dir, ref)
        if not rev:
            raise FileNotFoundError(f"本体 {embodiment_id} 的通道 {ref!r} 尚未指向任何版本")
    elif REVISION_RE.fullmatch(ref):
        rev = ref
    else:
        raise ValueError(f"非法版本引用 {ref!r}：请使用 active、draft 或 rNNNN")
    rev_dir = (emb_dir / "revisions" / rev).resolve()
    if not rev_dir.is_dir():
        raise FileNotFoundError(f"本体 {embodiment_id} 不存在版本 {rev}")
    return rev, rev_dir


def init_workspace(
    root: Path,
    embodiment_id: str,
    *,
    preset: str = "generic",
    mode: str = "auto",
    caller: str | None = None,
    caller_uid: int | None = None,
    local_owner: str | None = None,
    local_sim_admins: list[str] | None = None,
) -> Path:
    """Initialize `workspace/urdf` and starter `embodiment.yaml` for an embodiment.

    In shared Slurm root, requires existing `.acl.json` and `owner`/`sim_admin` authorization.
    When `local_owner` is supplied (local dev/test sandbox outside `/tmp/openflywheel/embodiments`), writes `.acl.json`.
    """
    validate_embodiment_id(embodiment_id)
    if preset not in MOUNT_PRESETS:
        raise ValueError(f"未知预设 {preset!r}，可选：{', '.join(sorted(MOUNT_PRESETS))}")
    root = Path(root)
    emb_dir = root / embodiment_id
    if local_owner is not None:
        if (
            root.resolve() == DEFAULT_EMBODIMENTS_DIR.resolve()
            and (caller_uid if caller_uid is not None else os.geteuid()) != 0
        ):
            raise PermissionError(
                "不能在共享目录 /tmp/openflywheel/embodiments 手动伪造 .acl.json；请通过平台登记并由 acl-sync 同步"
            )
        for sub in ("workspace/urdf", "revisions", "channels", "state", "_blobs"):
            (emb_dir / sub).mkdir(parents=True, exist_ok=True)
            _chmod_best_effort(emb_dir / sub, 0o2775)
        acl = {
            "embodiment_id": embodiment_id,
            "owner": local_owner,
            "sim_admins": sorted(set(local_sim_admins or [])),
            "in_code": False,
            "synced_at": time.time(),
        }
        (emb_dir / ".acl.json").write_text(json.dumps(acl, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        check_authorized(emb_dir, action="初始化工作区", caller=caller, caller_uid=caller_uid)

    ws = emb_dir / "workspace"
    for d in (ws / "urdf", emb_dir / "revisions", emb_dir / "channels", emb_dir / "state", emb_dir / "_blobs"):
        if not d.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            _chmod_best_effort(d, 0o2775)
    cfg_path = ws / "embodiment.yaml"
    if not cfg_path.exists():
        act = MOUNT_PRESETS[preset]["actuator"]
        cfg_path.write_text(
            STARTER_EMBODIMENT_YAML.format(
                embodiment_id=embodiment_id,
                mode=mode,
                preset=preset,
                actuator_type=act["type"],
                stiffness=act["stiffness"],
                damping=act["damping"],
            ),
            encoding="utf-8",
        )
        _chmod_best_effort(cfg_path, 0o664)
    return ws


def verify_revision(root: Path, embodiment_id: str, ref: str = "draft") -> dict:
    """Verify SHA-256 manifest integrity and static URDF FK of an immutable revision."""
    rev, rev_dir = resolve_revision_dir(root, embodiment_id, ref)
    manifest_path = rev_dir / "sha256.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"版本 {rev} 缺少 sha256.json")
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, want_sha in expected.items():
        fp = rev_dir / rel
        if not fp.is_file():
            errors.append(f"缺少文件：{rel}")
        elif sha256_file(fp) != want_sha:
            errors.append(f"校验和不匹配：{rel}")
    urdf_path = rev_dir / "robot.urdf"
    if not urdf_path.is_file():
        errors.append("缺少 robot.urdf")
    else:
        try:
            poses = compute_fk(ET.parse(urdf_path).getroot())
        except Exception as exc:
            errors.append(f"URDF FK 检查失败：{exc}")
            poses = {}
    if errors:
        raise ValueError(f"版本 {embodiment_id}@{rev} 校验失败：\n" + "\n".join(errors))
    spec = json.loads((rev_dir / "runtime_spec.json").read_text(encoding="utf-8"))
    return {
        "ok": True,
        "embodiment_id": embodiment_id,
        "revision": rev,
        "path": str(rev_dir),
        "files_checked": len(expected),
        "links": len(poses),
        "urdf_sha256": spec.get("urdf_sha256"),
        "source_mode": spec.get("source_mode"),
        "ee_dim": spec.get("ee_dim"),
        "action_dimension": spec.get("action_dimension"),
    }


def build_revision(
    root: Path,
    embodiment_id: str,
    *,
    note: str = "",
    base_dir: Path | None = None,
    allow_lfs_pointers: bool = False,
    allow_large: bool = False,
    max_file_mb: float | None = None,
    max_revision_mb: float | None = None,
    auto_prune: bool = True,
    keep_revisions: int | None = None,
    caller: str | None = None,
    caller_uid: int | None = None,
) -> dict:
    """Build an immutable revision from `workspace/`, dedup meshes into `_blobs/`, advance `draft`, and auto-prune."""
    validate_embodiment_id(embodiment_id)
    emb_dir = Path(root) / embodiment_id
    check_authorized(emb_dir, action="构建新版本", caller=caller, caller_uid=caller_uid)
    eff_name, _ = current_caller()
    actor = eff_name if caller is None else caller

    ws = emb_dir / "workspace"
    if not ws.is_dir():
        raise FileNotFoundError(f"工作区不存在：{ws}")
    revs_dir = emb_dir / "revisions"
    if not revs_dir.is_dir():
        revs_dir.mkdir(parents=True, exist_ok=True)
    channels_dir = emb_dir / "channels"
    if not channels_dir.is_dir():
        channels_dir.mkdir(parents=True, exist_ok=True)

    with _lock_file(emb_dir):
        rev = _next_revision(emb_dir)
        tmp_dir = revs_dir / f".tmp-{rev}-{secrets.token_hex(4)}"
        try:
            report = assemble_embodiment(
                embodiment_id,
                ws,
                tmp_dir,
                revision=rev,
                base_dir=base_dir,
                built_by=actor,
                note=note,
                allow_lfs_pointers=allow_lfs_pointers,
            )
            size_info = _check_revision_size(
                tmp_dir,
                max_file_mb=max_file_mb,
                max_revision_mb=max_revision_mb,
                allow_large=allow_large,
            )
            dedup_info = _dedup_revision_with_blobs(emb_dir, tmp_dir)
            final_dir = revs_dir / rev
            os.replace(tmp_dir, final_dir)
            _freeze_readonly(final_dir)
            _atomic_symlink(emb_dir / "channels" / "draft", f"../revisions/{rev}")
            _append_history(
                emb_dir,
                {
                    "action": "build",
                    "revision": rev,
                    "channel": "draft",
                    "by": actor,
                    "at": time.time(),
                    "note": note,
                    "source_mode": report["source_mode"],
                    "hand_side": report["hand_side"],
                    "mount_sides": report["mount_sides"],
                    "auto_mirrored": report["auto_mirrored"],
                    "ee_dim": report["ee_dim"],
                    "action_dimension": report["action_dimension"],
                    "urdf_sha256": report["urdf_sha256"],
                    "total_bytes": size_info["total_bytes"],
                    "dedup_saved_bytes": dedup_info["dedup_saved_bytes"],
                },
            )
            prune_res = None
            if auto_prune:
                keep_n = default_keep_revisions() if keep_revisions is None else max(0, int(keep_revisions))
                prune_res = _prune_locked(emb_dir, keep=keep_n, dry_run=False, actor=actor)
            warnings = list(report.get("warnings") or [])
            warnings.extend(size_info["warnings"])
            storage_stats = prune_res["storage"] if prune_res is not None else _embodiment_storage_stats(emb_dir)
            return {
                **report,
                "warnings": warnings,
                "path": str(final_dir),
                "channel": "draft",
                "overlay_env": f"OFW_ROBOT_OVERLAY={embodiment_id}@{rev}",
                "revision_bytes": size_info["total_bytes"],
                "dedup": dedup_info,
                "pruned_revisions": (prune_res or {}).get("removed_revisions", []),
                "storage": storage_stats,
            }
        except Exception:
            _unfreeze_for_cleanup(tmp_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            try:
                _gc_orphan_blobs(emb_dir)
            except OSError:
                pass
            raise


def prune_revisions(
    root: Path,
    embodiment_id: str,
    *,
    keep: int | None = None,
    dry_run: bool = False,
    caller: str | None = None,
    caller_uid: int | None = None,
) -> dict:
    """Prune unprotected old revisions (keeping active, draft, previous_active, and latest `keep`) + orphan blobs."""
    validate_embodiment_id(embodiment_id)
    emb_dir = Path(root) / embodiment_id
    check_authorized(emb_dir, action="清理旧版本", caller=caller, caller_uid=caller_uid)
    eff_name, _ = current_caller()
    actor = eff_name if caller is None else caller
    keep_n = default_keep_revisions() if keep is None else max(0, int(keep))
    with _lock_file(emb_dir):
        return _prune_locked(emb_dir, keep=keep_n, dry_run=dry_run, actor=actor)


def prune_all_embodiments(
    root: Path,
    *,
    keep: int | None = None,
    dry_run: bool = False,
    caller: str | None = None,
    caller_uid: int | None = None,
) -> dict:
    """Sweep all embodiments under `root` that the caller is authorized to prune."""
    root = Path(root)
    keep_n = default_keep_revisions() if keep is None else max(0, int(keep))
    results: list[dict] = []
    skipped_unauthorized: list[str] = []
    total_reclaimed = 0
    total_removed_revs = 0
    total_removed_blobs = 0
    if root.is_dir():
        for p in sorted(root.iterdir()):
            if not (p.is_dir() and EMBODIMENT_ID_RE.fullmatch(p.name)):
                continue
            try:
                res = prune_revisions(
                    root,
                    p.name,
                    keep=keep_n,
                    dry_run=dry_run,
                    caller=caller,
                    caller_uid=caller_uid,
                )
                results.append(res)
                total_reclaimed += res["reclaimed_bytes"]
                total_removed_revs += len(res["removed_revisions"])
                total_removed_blobs += res["blobs_removed"]
            except PermissionError:
                skipped_unauthorized.append(p.name)
    return {
        "ok": True,
        "dry_run": dry_run,
        "keep": keep_n,
        "embodiments_checked": len(results),
        "removed_revisions_total": total_removed_revs,
        "blobs_removed_total": total_removed_blobs,
        "reclaimed_bytes_total": total_reclaimed,
        "skipped_unauthorized": skipped_unauthorized,
        "results": results,
    }


def promote_revision(
    root: Path,
    embodiment_id: str,
    target: str = "draft",
    *,
    note: str = "",
    caller: str | None = None,
    caller_uid: int | None = None,
) -> dict:
    """Promote a verified revision (or `draft`) to `channels/active`."""
    validate_embodiment_id(embodiment_id)
    emb_dir = Path(root) / embodiment_id
    check_authorized(emb_dir, action="发布 active 版本", caller=caller, caller_uid=caller_uid)
    eff_name, _ = current_caller()
    actor = eff_name if caller is None else caller

    with _lock_file(emb_dir):
        verified = verify_revision(root, embodiment_id, target)
        rev = verified["revision"]
        prev_active = _read_channel_rev(emb_dir, "active")
        _atomic_symlink(emb_dir / "channels" / "active", f"../revisions/{rev}")
        _append_history(
            emb_dir,
            {
                "action": "promote",
                "revision": rev,
                "previous_active": prev_active,
                "channel": "active",
                "by": actor,
                "at": time.time(),
                "note": note,
                "urdf_sha256": verified["urdf_sha256"],
            },
        )
        return {
            "ok": True,
            "embodiment_id": embodiment_id,
            "active_revision": rev,
            "previous_active": prev_active,
            "path": verified["path"],
            "urdf_sha256": verified["urdf_sha256"],
            "overlay_env": f"OFW_ROBOT_OVERLAY={embodiment_id}@active",
        }


def rollback_revision(
    root: Path,
    embodiment_id: str,
    target: str | None = None,
    *,
    note: str = "",
    caller: str | None = None,
    caller_uid: int | None = None,
) -> dict:
    """Roll `channels/active` back to the previous active revision or an explicit `rNNNN`."""
    validate_embodiment_id(embodiment_id)
    emb_dir = Path(root) / embodiment_id
    check_authorized(emb_dir, action="回滚 active 版本", caller=caller, caller_uid=caller_uid)
    eff_name, _ = current_caller()
    actor = eff_name if caller is None else caller

    with _lock_file(emb_dir):
        cur_active = _read_channel_rev(emb_dir, "active")
        chosen = target
        if not chosen:
            for item in reversed(read_history(emb_dir)):
                if item.get("action") in ("promote", "rollback"):
                    prev = item.get("previous_active")
                    if prev and prev != cur_active and (emb_dir / "revisions" / prev).is_dir():
                        chosen = prev
                        break
        if not chosen:
            raise ValueError(f"本体 {embodiment_id} 没有可回滚的历史 active 版本；可显式指定 rNNNN")
        verified = verify_revision(root, embodiment_id, chosen)
        rev = verified["revision"]
        _atomic_symlink(emb_dir / "channels" / "active", f"../revisions/{rev}")
        _append_history(
            emb_dir,
            {
                "action": "rollback",
                "revision": rev,
                "previous_active": cur_active,
                "channel": "active",
                "by": actor,
                "at": time.time(),
                "note": note,
                "urdf_sha256": verified["urdf_sha256"],
            },
        )
        return {
            "ok": True,
            "embodiment_id": embodiment_id,
            "active_revision": rev,
            "previous_active": cur_active,
            "path": verified["path"],
            "urdf_sha256": verified["urdf_sha256"],
        }


def status_embodiment(root: Path, embodiment_id: str) -> dict:
    validate_embodiment_id(embodiment_id)
    emb_dir = Path(root) / embodiment_id
    if not emb_dir.is_dir():
        raise FileNotFoundError(f"Slurm 本体目录不存在：{emb_dir}")
    acl = None
    try:
        acl = read_acl(emb_dir)
    except PermissionError:
        acl = None
    revs_dir = emb_dir / "revisions"
    revisions: list[dict] = []
    if revs_dir.is_dir():
        for p in sorted(revs_dir.iterdir()):
            if not (p.is_dir() and REVISION_RE.fullmatch(p.name)):
                continue
            spec_p = p / "runtime_spec.json"
            spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {}
            revisions.append(
                {
                    "revision": p.name,
                    "source_mode": spec.get("source_mode"),
                    "hand_side": spec.get("hand_side"),
                    "mount_sides": spec.get("mount_sides"),
                    "auto_mirrored": spec.get("auto_mirrored"),
                    "arm_dim": spec.get("arm_dim"),
                    "ee_dim": spec.get("ee_dim"),
                    "action_dimension": spec.get("action_dimension"),
                    "urdf_sha256": spec.get("urdf_sha256"),
                    "built_at": spec.get("built_at"),
                    "built_by": spec.get("built_by"),
                    "note": spec.get("note") or "",
                }
            )
    return {
        "embodiment_id": embodiment_id,
        "slurm_dir": str(emb_dir),
        "owner": (acl or {}).get("owner"),
        "sim_admins": (acl or {}).get("sim_admins") or [],
        "in_code": bool((acl or {}).get("in_code")),
        "active_revision": _read_channel_rev(emb_dir, "active"),
        "draft_revision": _read_channel_rev(emb_dir, "draft"),
        "revisions": revisions[-50:],
        "history": read_history(emb_dir)[-30:],
        "storage": _embodiment_storage_stats(emb_dir),
    }


def list_embodiments(root: Path) -> list[dict]:
    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and EMBODIMENT_ID_RE.fullmatch(p.name):
            out.append(status_embodiment(root, p.name))
    return out


def _find_platform_api_key(explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip().removeprefix("Bearer ").strip()
    if env_key := os.environ.get("OFW_API_KEY", "").strip():
        return env_key.removeprefix("Bearer ").strip()
    for p in (Path.home() / ".config/openflywheel/api_key", Path.home() / ".config/openflywheel/api_key"):
        if p.is_file():
            val = p.read_text(encoding="utf-8").strip().removeprefix("Bearer ").strip()
            if val:
                return val
    return ""


def sync_to_platform(
    root: Path,
    embodiment_id: str,
    *,
    platform_url: str | None = None,
    api_key: str | None = None,
    action: str = "sync",
    note: str = "",
) -> dict:
    """Push current Slurm revision & channel metadata to the OpenFlywheel platform API."""
    st = status_embodiment(root, embodiment_id)
    key = _find_platform_api_key(api_key)
    if not key:
        raise RuntimeError(
            "未找到平台 API key：请设置 OFW_API_KEY 或写入 ~/.config/openflywheel/api_key"
            "（在平台右上角「密码与 API key」生成写 key）"
        )
    base = (platform_url or os.environ.get("OFW_PLATFORM_URL") or "http://127.0.0.1:10081").rstrip("/")
    payload = {
        "embodiment_id": embodiment_id,
        "slurm_dir": st["slurm_dir"],
        "active_revision": st["active_revision"],
        "draft_revision": st["draft_revision"],
        "revisions": st["revisions"][-20:],
        "action": action,
        "note": note,
    }
    req = urllib.request.Request(
        f"{base}/api/embodiments/revisions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw).get("error", raw)
        except ValueError:
            msg = raw
        raise RuntimeError(f"同步平台失败 (HTTP {exc.code}): {msg}") from None
