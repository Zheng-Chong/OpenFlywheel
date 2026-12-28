"""AST-based runtime vs offline package layering for `scripts/{g1d,dexhands,objects}`.

Used by `scripts/cluster/deploy/deploy.sh` (`install_datagen_cli` and `install_evald`) and
verified by `scripts/objects/test_pkg_layering.py` so offline asset importers, batch scripts,
evidence archives, and unreferenced historical pool JSONs never inflate Slurm release trees.
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
import json
from pathlib import Path
from typing import Any

GDO_DIRS = ("scripts/g1d", "scripts/dexhands", "scripts/objects")
GDO_PREFIXES = ("scripts.g1d", "scripts.dexhands", "scripts.objects")

# Subprocess entrypoints invoked by string command line rather than Python import.
SUBPROCESS_RUNTIME_ENTRYPOINTS = ("scripts/g1d/remote_policy.py",)

# Non-Python runtime data files verified to be loaded dynamically via Path(__file__) / open()
# and bare-import subpackage files used by scripts/g1d/build_asset.py::seat_wrist_camera().
EXTRA_RUNTIME_FILES = (
    "scripts/dexhands/g1d_sharpa_link_aabbs.json",
    "scripts/dexhands/sharpa_w01_se_collision_hulls.json",
    "scripts/g1d/dex1_camera/__init__.py",
    "scripts/g1d/dex1_camera/add_mount_lip.py",
    "scripts/g1d/dex1_camera/build.py",
    "scripts/g1d/dex1_camera/geometry.py",
    "scripts/g1d/dex1_camera/smooth_tail.py",
    "scripts/g1d/dex1_camera/mount_lip_profile.json",
    "scripts/g1d/dex1_camera/profile.json",
    "scripts/g1d/dex1_camera/tail_profile.json",
)

# Non-Python basenames that can match unrelated code strings (docs, evidence JSONs, etc.).
IGNORED_DATA_BASENAMES = frozenset(
    {
        "README.md",
        "SKILL.md",
        "LICENSE",
        "final_validation.json",
        "provenance.json",
        "selection.json",
    }
)

# Directory prefixes inside scripts/{g1d,dexhands,objects} that are strictly offline-only.
OFFLINE_DIR_PREFIXES = (
    "scripts/g1d/calib_toolkit/",
    "scripts/dexhands/evidence/",
    "scripts/dexhands/licenses/",
    "scripts/objects/sculta_recipes/",
)

# Representative offline-only modules that runtime code must NEVER import.
KNOWN_OFFLINE_MODULES = (
    "scripts/objects/sculta_to_usd.py",
    "scripts/objects/molmospaces_objaverse.py",
    "scripts/objects/molmospaces_thor.py",
    "scripts/objects/polyhaven_models.py",
    "scripts/objects/palatial.py",
    "scripts/objects/gso.py",
    "scripts/objects/usdcraft.py",
    "scripts/objects/fmb.py",
    "scripts/objects/manitwin.py",
    "scripts/objects/robocasa.py",
    "scripts/objects/simready.py",
    "scripts/objects/video2data.py",
    "scripts/objects/artvip.py",
    "scripts/objects/partnet_mobility.py",
    "scripts/objects/geniesim.py",
    "scripts/objects/projectsim.py",
    "scripts/objects/sand3d.py",
    "scripts/objects/usd_import_common.py",
    "scripts/objects/render_model.py",
    "scripts/dexhands/build_models.py",
    "scripts/dexhands/comprehensive_validate.py",
    "scripts/dexhands/tactile_validate.py",
)

# Profile definitions:
# - "datagen-cli": covers all of scripts/datagen (including *_layouts.py run by *-build.sbatch),
#   env, env_cfg, task, utils, src, scripts/platform, scripts/cluster.
# - "evald": shared by ofw-evald & ofw-collectd (run_batch/collect/export/audit/imaging_quality/
#   qc_publish/plugins + eval_run/collect_run/remote_policy). Excludes offline *_layouts.py and
#   the 5.6 MB object_names.json dictionary that only layout generators read.
DATAGEN_CLI_ROOTS = (
    "env",
    "env_cfg",
    "task",
    "utils",
    "src",
    "scripts/datagen",
    "scripts/platform",
    "scripts/cluster",
)

EVALD_ROOTS = (
    "env",
    "env_cfg",
    "task",
    "utils",
    "src/eval_client",
    "src/real2sim_deformables",
    "src/ofw_native",
    "scripts/platform/eval_run.py",
    "scripts/platform/collect_run.py",
    "scripts/datagen/_common.py",
    "scripts/datagen/_lerobot_exporter.py",
    "scripts/datagen/audit.py",
    "scripts/datagen/collect.py",
    "scripts/datagen/depth_video.py",
    "scripts/datagen/dexhand_policy.py",
    "scripts/datagen/early_abort.py",
    "scripts/datagen/experts.py",
    "scripts/datagen/export.py",
    "scripts/datagen/finalize.py",
    "scripts/datagen/imaging_quality.py",
    "scripts/datagen/pre_upload_check.py",
    "scripts/datagen/qc_publish.py",
    "scripts/datagen/run_batch.py",
    "scripts/datagen/plugins",
)

PROFILES: dict[str, tuple[str, ...]] = {
    "datagen-cli": DATAGEN_CLI_ROOTS,
    "evald": EVALD_ROOTS,
}


def _file_to_mod(root: Path, path: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _mod_to_file(root: Path, mod: str) -> Path | None:
    if not mod:
        return None
    p = root / Path(*mod.split("."))
    py = p.with_suffix(".py")
    if py.is_file():
        return py
    init = p / "__init__.py"
    if init.is_file():
        return init
    return None


def _is_test_path(rel_posix: str) -> bool:
    name = Path(rel_posix).name
    return (name.startswith("test_") and name.endswith(".py")) or "/tests/" in rel_posix


def _iter_profile_root_files(root: Path, roots: tuple[str, ...]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for entry in roots:
        target = root / entry
        if not target.exists():
            continue
        candidates = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for p in candidates:
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            if _is_test_path(rel):
                continue
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def parse_python_imports(root: Path, path: Path, *, resolve_bare_in_pkg: str | None = None) -> set[str]:
    """Return dotted module names referenced by Import, ImportFrom, or literal __import__/import_module."""
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return set()

    pkg = _file_to_mod(root, path)
    pkg_parts = pkg.split(".") if pkg else []
    if path.name != "__init__.py" and pkg_parts:
        pkg_parts = pkg_parts[:-1]

    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
                if resolve_bare_in_pkg and "." not in alias.name:
                    cand = f"{resolve_bare_in_pkg}.{alias.name}"
                    if _mod_to_file(root, cand) is not None:
                        mods.add(cand)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                prefix = ".".join(base)
                if prefix and node.module:
                    full = f"{prefix}.{node.module}"
                else:
                    full = node.module or prefix
            else:
                full = node.module or ""
                if resolve_bare_in_pkg and full and "." not in full:
                    cand_pkg = f"{resolve_bare_in_pkg}.{full}"
                    if _mod_to_file(root, cand_pkg) is not None:
                        full = cand_pkg
            if full:
                mods.add(full)
                for alias in node.names:
                    if alias.name != "*":
                        cand = f"{full}.{alias.name}"
                        if _mod_to_file(root, cand) is not None:
                            mods.add(cand)
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if fn_name in ("__import__", "import_module") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    mods.add(arg0.value)
    return mods


def _extract_code_strings(path: Path) -> set[str]:
    """Extract non-docstring string literals from a Python file."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            out.add(node.value)
    return out


def compute_runtime_gdo_files(root: Path, profile: str = "datagen-cli") -> tuple[set[str], set[str]]:
    """Return `(runtime_py_files, runtime_data_files)` under `scripts/{g1d,dexhands,objects}` for `profile`."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {sorted(PROFILES)}")
    root = root.resolve()
    root_files = _iter_profile_root_files(root, PROFILES[profile])

    seeds: set[str] = set()
    for ep in SUBPROCESS_RUNTIME_ENTRYPOINTS:
        if (root / ep).is_file():
            seeds.add(ep)
    for extra in EXTRA_RUNTIME_FILES:
        if extra.endswith(".py") and (root / extra).is_file():
            seeds.add(extra)

    for pf in root_files:
        for mod in parse_python_imports(root, pf):
            if mod.startswith(GDO_PREFIXES):
                resolved = _mod_to_file(root, mod)
                if resolved is not None:
                    seeds.add(resolved.relative_to(root).as_posix())

    closure_py: set[str] = set(seeds)
    q = deque(sorted(seeds))
    while q:
        cur_rel = q.popleft()
        cur_path = root / cur_rel
        # Resolve bare sibling imports inside the same scripts/{g1d,dexhands,objects} package.
        pkg_prefix = None
        for gdo_dir in GDO_DIRS:
            if cur_rel.startswith(gdo_dir + "/"):
                pkg_prefix = gdo_dir.replace("/", ".")
                break
        for mod in parse_python_imports(root, cur_path, resolve_bare_in_pkg=pkg_prefix):
            if mod.startswith(GDO_PREFIXES):
                resolved = _mod_to_file(root, mod)
                if resolved is not None:
                    rel = resolved.relative_to(root).as_posix()
                    if rel not in closure_py:
                        closure_py.add(rel)
                        q.append(rel)

    # Identify non-Python runtime data files referenced by non-docstring string literals.
    runtime_data: set[str] = {f for f in EXTRA_RUNTIME_FILES if not f.endswith(".py") and (root / f).is_file()}
    code_strings: set[str] = set()
    scan_paths = set(root_files) | {root / r for r in closure_py}
    for sp in scan_paths:
        code_strings |= _extract_code_strings(sp)

    for gdo_dir in GDO_DIRS:
        dp = root / gdo_dir
        if not dp.is_dir():
            continue
        for p in sorted(dp.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".py":
                continue
            rel = p.relative_to(root).as_posix()
            if any(rel.startswith(pref) for pref in OFFLINE_DIR_PREFIXES):
                continue
            base = p.name
            if len(base) < 5 or base in IGNORED_DATA_BASENAMES:
                continue
            if p.suffix not in (".json", ".yml", ".yaml"):
                continue
            if any(base in s for s in code_strings):
                runtime_data.add(rel)

    return closure_py, runtime_data


def prune_stage(
    repo_root: Path,
    stage_dir: Path,
    *,
    profile: str = "datagen-cli",
    label: str | None = None,
) -> dict[str, Any]:
    """Prune offline-only files from `stage_dir/{scripts/g1d,scripts/dexhands,scripts/objects}`.

    Raises `RuntimeError` if any required runtime file present in `repo_root` is missing from `stage_dir`.
    """
    repo_root = repo_root.resolve()
    stage_dir = stage_dir.resolve()
    runtime_py, runtime_data = compute_runtime_gdo_files(repo_root, profile=profile)
    keep = runtime_py | runtime_data

    # Verify required runtime files actually exist in stage_dir (catches archive list regressions).
    missing = sorted(rel for rel in keep if (repo_root / rel).is_file() and not (stage_dir / rel).is_file())
    if missing:
        raise RuntimeError(
            f"pkg_layering({profile}): {len(missing)} required runtime file(s) missing in {stage_dir}: {missing[:10]}"
        )

    before_files = 0
    before_bytes = 0
    removed_files = 0
    removed_bytes = 0
    kept_files = 0
    kept_bytes = 0

    for gdo_dir in GDO_DIRS:
        sd = stage_dir / gdo_dir
        if not sd.is_dir():
            continue
        for p in sorted(sd.rglob("*"), reverse=True):
            if p.is_file():
                rel = p.relative_to(stage_dir).as_posix()
                sz = p.stat().st_size
                before_files += 1
                before_bytes += sz
                if rel in keep:
                    kept_files += 1
                    kept_bytes += sz
                else:
                    p.unlink()
                    removed_files += 1
                    removed_bytes += sz
            elif p.is_dir():
                try:
                    p.rmdir()
                except OSError:
                    pass

    pct = (100.0 * removed_bytes / before_bytes) if before_bytes > 0 else 0.0
    stats = {
        "profile": profile,
        "label": label or profile,
        "before_files": before_files,
        "before_kb": round(before_bytes / 1024.0, 1),
        "kept_files": kept_files,
        "kept_kb": round(kept_bytes / 1024.0, 1),
        "removed_files": removed_files,
        "removed_kb": round(removed_bytes / 1024.0, 1),
        "reduction_pct": round(pct, 1),
        "runtime_py_count": len(runtime_py),
        "runtime_data_count": len(runtime_data),
    }
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_report = sub.add_parser("report", help="Print runtime closure & size stats without deleting anything")
    p_report.add_argument("repo_root", type=Path)
    p_report.add_argument("--profile", choices=sorted(PROFILES), default="datagen-cli")
    p_report.add_argument("--json", action="store_true")

    p_prune = sub.add_parser("prune", help="Prune offline files from a staged deploy tree")
    p_prune.add_argument("repo_root", type=Path)
    p_prune.add_argument("stage_dir", type=Path)
    p_prune.add_argument("--profile", choices=sorted(PROFILES), default="datagen-cli")
    p_prune.add_argument("--label", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "report":
        py_files, data_files = compute_runtime_gdo_files(args.repo_root, profile=args.profile)
        keep = py_files | data_files
        total_b = 0
        kept_b = 0
        total_n = 0
        for gdo_dir in GDO_DIRS:
            dp = args.repo_root / gdo_dir
            if not dp.is_dir():
                continue
            for p in dp.rglob("*"):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                total_n += 1
                sz = p.stat().st_size
                total_b += sz
                if p.relative_to(args.repo_root).as_posix() in keep:
                    kept_b += sz
        info = {
            "profile": args.profile,
            "raw_files": total_n,
            "raw_kb": round(total_b / 1024.0, 1),
            "kept_files": len(keep),
            "kept_kb": round(kept_b / 1024.0, 1),
            "runtime_py": len(py_files),
            "runtime_data": len(data_files),
            "reduction_pct": round(100.0 * (total_b - kept_b) / total_b, 1) if total_b else 0.0,
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(
                f"pkg_layering[{info['profile']}]: {info['raw_files']} -> {info['kept_files']} files, "
                f"{info['raw_kb']:.1f} -> {info['kept_kb']:.1f} KB (-{info['reduction_pct']:.1f}%)"
            )
        return 0

    stats = prune_stage(args.repo_root, args.stage_dir, profile=args.profile, label=args.label)
    print(
        f"pkg_layering[{stats['label']}]: {stats['before_files']} -> {stats['kept_files']} files, "
        f"{stats['before_kb']:.1f} -> {stats['kept_kb']:.1f} KB "
        f"(removed {stats['removed_files']} files / {stats['removed_kb']:.1f} KB, -{stats['reduction_pct']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
