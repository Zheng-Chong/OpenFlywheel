#!/usr/bin/env python3
"""Bake fixed G1-D body finishes and black trim STLs into one or more robot asset directories.

Usage:
    python scripts/g1d/bake_robot_appearance.py real2sim/robot/g1d_wuji_hand2_1_with_glove ...
    python scripts/g1d/bake_robot_appearance.py --all-repo
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.robot_manager.robot_config._g1d_bake import (  # noqa: E402
    DEFAULT_G1D_V4_MESHES,
    bake_g1d_body_appearance,
    is_baked_g1d_appearance,
    is_lfs_pointer_bytes,
)

REPO_G1D_ROBOT_DIRS = (
    "g1d_aurora_lite_ws",
    "g1d_inspire_rh56dftp",
    "g1d_sharpa_wave",
    "g1d_sharpa_wave_w01_se",
    "g1d_wuji_hand2_1",
    "g1d_wuji_hand2_1_with_glove",
    "g1d_wuji_hand2_2",
    "g1d_wuji_hand2_2_with_glove",
)

# Standalone non-G1-D URDFs inside a robot folder that should not be treated as a full G1-D robot.
_SKIP_URDF_NAMES = {"aurora_lite_ws.urdf"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_g1d_urdf(root: ET.Element) -> bool:
    names = {link.get("name") for link in root.findall("link")}
    return "AGV_link" in names or "left_elbow_link" in names


def bake_robot_dir(robot_dir: Path, *, fallback_mesh_dir: Path = DEFAULT_G1D_V4_MESHES) -> dict[str, int]:
    robot_dir = robot_dir.resolve()
    urdfs = sorted(p for p in robot_dir.glob("*.urdf") if p.name not in _SKIP_URDF_NAMES)
    if not urdfs:
        raise FileNotFoundError(f"No G1-D .urdf files found in {robot_dir}")

    updated_urdfs: list[Path] = []
    written_stls: list[Path] = []
    for urdf_path in urdfs:
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        if not _is_g1d_urdf(root):
            continue
        written = bake_g1d_body_appearance(root, robot_dir, fallback_mesh_dir=fallback_mesh_dir)
        assert is_baked_g1d_appearance(root), f"Baked check failed on {urdf_path}"
        ET.indent(root, space="  ")
        tree.write(urdf_path, encoding="utf-8", xml_declaration=True)
        # Ensure trailing newline matches existing repo URDF formatting.
        text = urdf_path.read_text(encoding="utf-8")
        if not text.endswith("\n"):
            urdf_path.write_text(text + "\n", encoding="utf-8")
        updated_urdfs.append(urdf_path)
        written_stls.extend(written)

    # Update sha256.json if present, preserving existing hashes for untouched LFS pointers.
    manifest_path = robot_dir / "sha256.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        updated: dict[str, str] = {}
        for p in sorted(robot_dir.rglob("*")):
            if not p.is_file() or p.name == "sha256.json":
                continue
            rel = p.relative_to(robot_dir).as_posix()
            raw = p.read_bytes()
            if is_lfs_pointer_bytes(raw) and rel in existing:
                updated[rel] = existing[rel]
            else:
                updated[rel] = hashlib.sha256(raw).hexdigest()
        manifest_path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {"urdfs": len(updated_urdfs), "stls": len(set(written_stls))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot_dirs", nargs="*", type=Path, help="Robot asset directories to bake")
    parser.add_argument("--all-repo", action="store_true", help="Bake all assembled G1-D robot directories in repo")
    parser.add_argument("--fallback-meshes", type=Path, default=DEFAULT_G1D_V4_MESHES)
    args = parser.parse_args(argv)

    targets = list(args.robot_dirs)
    if args.all_repo:
        targets.extend(ROOT / "real2sim" / "robot" / name for name in REPO_G1D_ROBOT_DIRS)
    if not targets:
        parser.error("Provide one or more robot directories or pass --all-repo")

    for target in targets:
        summary = bake_robot_dir(target, fallback_mesh_dir=args.fallback_meshes)
        print(f"baked {target.name}: {summary['urdfs']} urdf(s), {summary['stls']} trim STL(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
