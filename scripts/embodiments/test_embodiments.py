"""CPU tests for Slurm non-code embodiment iteration, single-hand G1-D auto-assembly, ACLs, and runtime overlay."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env.robot_manager import runtime_embodiment  # noqa: E402
from scripts.embodiments import assembler, store  # noqa: E402
from utils import pipeline_utils  # noqa: E402


def _write_binary_stl(path: Path, triangles: list[tuple[tuple[float, float, float], ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"synthetic binary stl".ljust(80, b"\x00")
    buf = bytearray(header + struct.pack("<I", len(triangles)))
    for v0, v1, v2 in triangles:
        e1 = np.array(v1) - np.array(v0)
        e2 = np.array(v2) - np.array(v0)
        n = np.cross(e1, e2)
        norm = float(np.linalg.norm(n))
        if norm > 1e-12:
            n = n / norm
        buf += struct.pack("<3f3f3f3fH", *n, *v0, *v1, *v2, 0)
    path.write_bytes(bytes(buf))


def _read_binary_stl_verts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    assert len(data) == 84 + 50 * n
    dt = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    arr = np.frombuffer(data[84:], dtype=dt)
    return arr["n"], arr["v"].reshape(-1, 3, 3)


def _write_ascii_stl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "solid finger\n"
        "  facet normal 0 0 1\n"
        "    outer loop\n"
        "      vertex 0 0.01 0\n"
        "      vertex 0.02 0.01 0\n"
        "      vertex 0.01 0.03 0\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid finger\n",
        encoding="utf-8",
    )


def _write_obj(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "v 0.0 0.01 0.0\nv 0.02 0.01 0.0\nv 0.01 0.03 0.01\nvn 0.0 1.0 0.0\nf 1//1 2//1 3//1\n",
        encoding="utf-8",
    )


def _make_single_hand_workspace(ws: Path, *, urdf_name: str = "right_hand.urdf", side_prefix: str = "right_") -> Path:
    """Create a synthetic single dexterous hand URDF with binary/ASCII STL, OBJ, and revolute/prismatic joints."""
    urdf_dir = ws / "urdf"
    meshes_dir = urdf_dir / "meshes"
    # Right-handed tetrahedron with +Y offset so signed volume & Y-mirroring are testable.
    tri_base = [
        ((0.0, 0.01, 0.0), (0.02, 0.01, 0.0), (0.0, 0.03, 0.0)),
        ((0.0, 0.01, 0.0), (0.0, 0.03, 0.0), (0.0, 0.01, 0.02)),
        ((0.0, 0.01, 0.0), (0.0, 0.01, 0.02), (0.02, 0.01, 0.0)),
        ((0.02, 0.01, 0.0), (0.0, 0.01, 0.02), (0.0, 0.03, 0.0)),
    ]
    _write_binary_stl(meshes_dir / "palm.stl", tri_base)
    _write_ascii_stl(meshes_dir / "thumb.stl")
    _write_obj(meshes_dir / "index.obj")

    p = side_prefix
    urdf_xml = f"""<?xml version="1.0"?>
<robot name="hw_hand">
  <link name="{p}palm">
    <inertial>
      <origin xyz="0.01 0.02 0.03" rpy="0.1 0.2 0.3"/>
      <mass value="0.45"/>
      <inertia ixx="1e-4" ixy="2e-5" ixz="3e-5" iyy="1.5e-4" iyz="-4e-5" izz="2e-4"/>
    </inertial>
    <visual>
      <origin xyz="0 0.005 0" rpy="0 0 0"/>
      <geometry><mesh filename="package://hw_hand/meshes/palm.stl"/></geometry>
      <material name="{p}dark"><color rgba="0.1 0.1 0.12 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0.005 0" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/palm.stl"/></geometry>
    </collision>
  </link>
  <link name="{p}thumb_distal">
    <inertial>
      <origin xyz="0 0.01 0.02" rpy="0 0 0"/>
      <mass value="0.08"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/thumb.stl"/></geometry>
    </visual>
  </link>
  <link name="{p}index_tip">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.05"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/index.obj"/></geometry>
    </visual>
  </link>
  <joint name="{p}thumb_flex_joint" type="revolute">
    <parent link="{p}palm"/>
    <child link="{p}thumb_distal"/>
    <origin xyz="0.02 0.03 0.05" rpy="0.15 -0.25 0.4"/>
    <axis xyz="0.2 0.9 -0.1"/>
    <limit lower="0.0" upper="1.4" effort="4.0" velocity="6.0"/>
  </joint>
  <joint name="{p}index_slide_joint" type="prismatic">
    <parent link="{p}palm"/>
    <child link="{p}index_tip"/>
    <origin xyz="0.01 -0.02 0.08" rpy="0 0 0"/>
    <axis xyz="0.0 1.0 0.0"/>
    <limit lower="0.0" upper="0.04" effort="10.0" velocity="0.5"/>
  </joint>
</robot>
"""
    out = urdf_dir / urdf_name
    out.write_text(urdf_xml, encoding="utf-8")
    return out


def test_single_hand_auto_mirror_assembly_and_geometry(tmp_path):
    """Dropping only a single right-hand URDF auto-mirrors URDF + STL/OBJ meshes and mounts onto both G1-D arms."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(
        emb_root,
        "g1d_hw_single",
        preset="wuji",
        local_owner="hw_owner",
        local_sim_admins=["admin1"],
    )
    _make_single_hand_workspace(ws)

    res = store.build_revision(
        emb_root,
        "g1d_hw_single",
        note="first single-hand drop",
        allow_lfs_pointers=True,
        caller="hw_owner",
        caller_uid=20001,
    )
    assert res["ok"] is True
    assert res["revision"] == "r0001"
    assert res["source_mode"] == "single_hand"
    assert res["hand_side"] == "right"
    assert res["mount_sides"] == ["left", "right"]
    assert res["auto_mirrored"] is True
    assert res["arm_dim"] == [7, 7]
    assert res["ee_dim"] == [2, 2]
    assert res["action_dimension"] == 18

    rev_dir = Path(res["path"])
    assert (rev_dir / "robot.urdf").is_file()
    assert (rev_dir / "left_robot_config.yml").is_file()
    assert (rev_dir / "right_robot_config.yml").is_file()
    assert (rev_dir / "model_contract.json").is_file()
    assert (rev_dir / "vendor_dynamics.json").is_file()
    assert (rev_dir / "runtime_spec.json").is_file()
    assert (rev_dir / "sha256.json").is_file()

    # Verify mirrored URDF math: origins, revolute axial vector, prismatic polar vector, inertia tensor.
    root = ET.parse(rev_dir / "robot.urdf").getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}
    assert "left_palm" in links and "right_palm" in links
    assert "left_thumb_flex_joint" in joints and "right_thumb_flex_joint" in joints

    l_inert = links["left_palm"].find("inertial/inertia")
    assert math.isclose(float(l_inert.get("ixy")), -2e-5, rel_tol=1e-6)
    assert math.isclose(float(l_inert.get("iyz")), 4e-5, rel_tol=1e-6)
    assert math.isclose(float(l_inert.get("ixz")), 3e-5, rel_tol=1e-6)

    l_rev_axis = [float(x) for x in joints["left_thumb_flex_joint"].find("axis").get("xyz").split()]
    assert np.allclose(l_rev_axis, [-0.2, 0.9, 0.1])  # axial vector (-ax, +ay, -az)

    l_pris_axis = [float(x) for x in joints["left_index_slide_joint"].find("axis").get("xyz").split()]
    assert np.allclose(l_pris_axis, [0.0, -1.0, 0.0])  # polar vector (+ax, -ay, +az)

    # Verify binary STL Y-mirroring preserves outward winding (positive signed tetrahedron volume).
    _, r_verts = _read_binary_stl_verts(rev_dir / "meshes/right/palm.stl")
    l_norms, l_verts = _read_binary_stl_verts(rev_dir / "meshes/left/palm.stl")
    assert np.allclose(l_verts[:, :, 1].min(), -r_verts[:, :, 1].max())
    # Recomputed normals match right-handed winding of mirrored triangles
    e1 = l_verts[:, 1] - l_verts[:, 0]
    e2 = l_verts[:, 2] - l_verts[:, 0]
    recomp = np.cross(e1, e2)
    recomp /= np.linalg.norm(recomp, axis=1, keepdims=True)
    assert np.allclose(l_norms, recomp, atol=1e-5)

    # Verify OBJ Y-mirroring & reversed face winding
    l_obj = (rev_dir / "meshes/left/index.obj").read_text(encoding="utf-8")
    assert "v 0.0 -0.01 0.0" in l_obj
    assert "vn 0.0 -1 0.0" in l_obj
    assert "f 1//1 3//1 2//1" in l_obj

    # Verify exact wrist-relative FK symmetry between left & right fingertips at both q=0 and flexed q=0.5 rad!
    for q_flex in (0.0, 0.5):
        poses = assembler.compute_fk(root, {"left_thumb_flex_joint": q_flex, "right_thumb_flex_joint": q_flex})
        l_rel = np.linalg.inv(poses["left_wrist_yaw_link"]) @ poses["left_thumb_distal"]
        r_rel = np.linalg.inv(poses["right_wrist_yaw_link"]) @ poses["right_thumb_distal"]
        assert np.allclose([l_rel[0, 3], l_rel[2, 3]], [r_rel[0, 3], r_rel[2, 3]], atol=1e-9)
        assert math.isclose(l_rel[1, 3], -r_rel[1, 3], abs_tol=1e-9)

    # Verify immutable read-only freeze on built revision
    assert (stat.S_IMODE((rev_dir / "robot.urdf").stat().st_mode) & 0o222) == 0


def test_unprefixed_single_hand_and_single_arm_mount(tmp_path):
    """Unprefixed hand links are cleanly namespaced, and mount_sides='right' mounts only one side."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_unprefixed", local_owner="alice", local_sim_admins=[])
    _make_single_hand_workspace(ws, urdf_name="hand.urdf", side_prefix="")
    (ws / "embodiment.yaml").write_text("mode: single_hand\nhand_side: right\nmount_sides: right\n", encoding="utf-8")

    res = store.build_revision(emb_root, "g1d_unprefixed", allow_lfs_pointers=True, caller="alice", caller_uid=20001)
    assert res["auto_mirrored"] is False
    assert res["mount_sides"] == ["right"]
    assert res["ee_dim"] == [0, 2]


def test_dual_hand_with_custom_flange_and_full_robot_mode(tmp_path):
    """Verify both dual-hand assembly (with adapter flange STL) and pre-assembled full-robot URDF mode."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_dual_hw", preset="sharpa", local_owner="alice", local_sim_admins=[])
    _make_single_hand_workspace(ws, urdf_name="left_hand.urdf", side_prefix="left_")
    _make_single_hand_workspace(ws, urdf_name="right_hand.urdf", side_prefix="right_")
    _write_binary_stl(ws / "urdf/flange.stl", [((0, 0, 0), (0.02, 0, 0), (0, 0.02, 0.01))])
    (ws / "embodiment.yaml").write_text(
        "mode: auto\npreset: sharpa\nmount:\n  flange_offset_m: 0.008\n  flange_stl: urdf/flange.stl\n",
        encoding="utf-8",
    )

    dual_res = store.build_revision(emb_root, "g1d_dual_hw", allow_lfs_pointers=True, caller="alice", caller_uid=20001)
    assert dual_res["source_mode"] == "dual_hand"
    assert dual_res["auto_mirrored"] is False
    assert dual_res["ee_dim"] == [2, 2]
    dual_root = ET.parse(Path(dual_res["path"]) / "robot.urdf").getroot()
    link_names = {link.get("name") for link in dual_root.findall("link")}
    assert "left_adapter_flange" in link_names and "right_adapter_flange" in link_names

    # Now feed the assembled full-robot URDF + meshes back into a fresh full_robot workspace!
    ws_full = store.init_workspace(emb_root, "g1d_full_drop", local_owner="alice", local_sim_admins=[])
    rev_src = Path(dual_res["path"])
    (ws_full / "urdf/robot.urdf").write_bytes((rev_src / "robot.urdf").read_bytes())
    import shutil

    shutil.copytree(rev_src / "meshes", ws_full / "urdf/meshes")
    full_res = store.build_revision(
        emb_root, "g1d_full_drop", allow_lfs_pointers=True, caller="alice", caller_uid=20001
    )
    assert full_res["source_mode"] == "full_robot"
    assert full_res["ee_dim"] == [2, 2]
    assert full_res["action_dimension"] == 18


def test_acl_enforcement_promote_rollback_and_tamper_detection(tmp_path):
    """Only embodiment owner + sim_admin may build/promote/rollback; tampering blocks promotion."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_acl_test", local_owner="owner_u", local_sim_admins=["sim_admin_u"])
    _make_single_hand_workspace(ws)

    # Unauthorized member rejected on build/promote/rollback/init
    with pytest.raises(PermissionError, match="无权"):
        store.build_revision(emb_root, "g1d_acl_test", allow_lfs_pointers=True, caller="random_u", caller_uid=20099)
    with pytest.raises(PermissionError, match="无权"):
        store.init_workspace(emb_root, "g1d_acl_test", caller="random_u", caller_uid=20099)

    # Owner builds r0001, sim_admin builds r0002
    r1 = store.build_revision(
        emb_root, "g1d_acl_test", note="v1", allow_lfs_pointers=True, caller="owner_u", caller_uid=20001
    )
    r2 = store.build_revision(
        emb_root, "g1d_acl_test", note="v2", allow_lfs_pointers=True, caller="sim_admin_u", caller_uid=20002
    )
    assert (r1["revision"], r2["revision"]) == ("r0001", "r0002")

    # Random member cannot promote
    with pytest.raises(PermissionError, match="无权"):
        store.promote_revision(emb_root, "g1d_acl_test", "r0001", caller="random_u", caller_uid=20099)

    # Promote r0001 -> active, then r0002 -> active, then rollback -> r0001
    p1 = store.promote_revision(emb_root, "g1d_acl_test", "r0001", caller="owner_u", caller_uid=20001)
    assert p1["active_revision"] == "r0001"
    p2 = store.promote_revision(emb_root, "g1d_acl_test", "draft", caller="sim_admin_u", caller_uid=20002)
    assert p2["active_revision"] == "r0002" and p2["previous_active"] == "r0001"
    rb = store.rollback_revision(emb_root, "g1d_acl_test", caller="owner_u", caller_uid=20001)
    assert rb["active_revision"] == "r0001" and rb["previous_active"] == "r0002"

    # Missing .acl.json is fail-closed
    (emb_root / "g1d_acl_test/.acl.json").unlink()
    with pytest.raises(PermissionError, match="缺少权限清单"):
        store.build_revision(emb_root, "g1d_acl_test", allow_lfs_pointers=True, caller="owner_u", caller_uid=20001)

    # Tamper detection on sha256.json
    rev2 = emb_root / "g1d_acl_test/revisions/r0002"
    os.chmod(rev2, 0o755)
    os.chmod(rev2 / "robot.urdf", 0o644)
    (rev2 / "robot.urdf").write_text("<robot name='tampered'/>", encoding="utf-8")
    with pytest.raises(ValueError, match="校验和不匹配"):
        store.verify_revision(emb_root, "g1d_acl_test", "r0002")


def test_mesh_traversal_and_lfs_rejection(tmp_path):
    """Rejects path traversal outside workspace and unpulled Git LFS pointers unless explicitly allowed."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_bad_mesh", local_owner="alice", local_sim_admins=[])
    outside = tmp_path / "secret.stl"
    outside.write_bytes(b"secret")
    (ws / "urdf/hand.urdf").write_text(
        '<robot name="h"><link name="p"><visual><geometry>'
        '<mesh filename="../../../secret.stl"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="not found inside allowed"):
        store.build_revision(emb_root, "g1d_bad_mesh", allow_lfs_pointers=True, caller="alice", caller_uid=20001)

    # LFS pointer rejected by default
    (ws / "urdf/lfs.stl").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n", encoding="utf-8"
    )
    (ws / "urdf/hand.urdf").write_text(
        '<robot name="h"><link name="p"><visual><geometry>'
        '<mesh filename="lfs.stl"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Git LFS pointer"):
        store.build_revision(emb_root, "g1d_bad_mesh", allow_lfs_pointers=False, caller="alice", caller_uid=20001)


def test_runtime_overlay_isolation_and_non_code_loading(tmp_path, monkeypatch):
    """In-code embodiments stay isolated without OFW_ROBOT_OVERLAY; non-code embodiments load without code deploy."""
    emb_root = tmp_path / "embodiments"
    # 1. Existing in-code embodiment iteration
    ws_existing = store.init_workspace(emb_root, "g1d_sharpa_wave_w01_se", local_owner="alice", local_sim_admins=[])
    _make_single_hand_workspace(ws_existing)
    r_ex = store.build_revision(
        emb_root, "g1d_sharpa_wave_w01_se", allow_lfs_pointers=True, caller="alice", caller_uid=20001
    )

    monkeypatch.setenv("OFW_EMBODIMENTS_DIR", str(emb_root))
    monkeypatch.delenv("OFW_ROBOT_OVERLAY", raising=False)

    # Without overlay, existing in-code embodiment is NOT affected!
    assert runtime_embodiment.resolve_overlay_dir("g1d_sharpa_wave_w01_se") is None
    assert runtime_embodiment.resolve_robot_dir("g1d_sharpa_wave_w01_se", tmp_path / "Assets/Robots") == (
        tmp_path / "Assets/Robots/g1d_sharpa_wave_w01_se"
    )

    # With explicit opt-in overlay, resolves to pinned immutable revision dir!
    monkeypatch.setenv("OFW_ROBOT_OVERLAY", "g1d_sharpa_wave_w01_se@draft")
    assert runtime_embodiment.resolve_overlay_dir("g1d_sharpa_wave_w01_se") == Path(r_ex["path"]).resolve()

    # 2. Brand-new non-code embodiment
    ws_new = store.init_workspace(emb_root, "g1d_hw_brand_new", local_owner="alice", local_sim_admins=[])
    _make_single_hand_workspace(ws_new)
    r_new = store.build_revision(
        emb_root, "g1d_hw_brand_new", allow_lfs_pointers=True, caller="alice", caller_uid=20001
    )

    # Unpromoted draft is NOT loaded implicitly
    monkeypatch.delenv("OFW_ROBOT_OVERLAY", raising=False)
    with pytest.raises(ValueError, match="仅有 draft 版本"):
        runtime_embodiment.resolve_overlay_dir("g1d_hw_brand_new")

    # Explicit @draft works for hardware testing
    monkeypatch.setenv("OFW_ROBOT_OVERLAY", "g1d_hw_brand_new@draft")
    cfg = pipeline_utils.get_embodiment_config_by_robot_type("arm", "g1d_hw_brand_new", key="left")
    assert Path(cfg["robot_file"]) == Path(r_new["path"]).resolve()
    assert len(cfg["robot_config"]["gripper_joints_name"]) == 2
    assert runtime_embodiment.resolve_runtime_class_spec("g1d_hw_brand_new") == {
        "module": "g1d_dexhands",
        "classes": ("DexHandLeft", "DexHandRight"),
    }

    # After promote, loads implicitly without OFW_ROBOT_OVERLAY and supplies action dims
    store.promote_revision(emb_root, "g1d_hw_brand_new", "draft", caller="alice", caller_uid=20001)
    monkeypatch.delenv("OFW_ROBOT_OVERLAY", raising=False)
    assert runtime_embodiment.resolve_overlay_dir("g1d_hw_brand_new") == Path(r_new["path"]).resolve()
    dim_info = pipeline_utils.get_robot_action_dim_info(
        {"config": {"robot": "g1d_hw_brand_new"}, "robot": {"robots": [{"robot_name": "g1d_hw_brand_new"}]}}
    )
    assert dim_info == {"arm_dim": [7, 7], "ee_dim": [2, 2]}


def test_ofw_embodiment_cli_end_to_end(tmp_path):
    """Exercise embodiment CLI wrapper end-to-end when present."""
    cli = ROOT / "scripts/cluster/node/ofw-embodiment"
    if not cli.is_file():
        pytest.skip("optional cluster CLI wrapper not present")
    emb_root = tmp_path / "embodiments"
    me, _ = store.current_caller()

    def run(*args):
        return subprocess.run(
            [sys.executable, str(cli), "--root", str(emb_root), "--json", *args],
            capture_output=True,
            text=True,
        )

    r_init = run("init", "g1d_cli_hand", "--preset", "generic", "--local-owner", me)
    assert r_init.returncode == 0, r_init.stderr
    _make_single_hand_workspace(emb_root / "g1d_cli_hand/workspace")

    r_build = run("build", "g1d_cli_hand", "--allow-lfs-pointers", "-m", "cli build 1")
    assert r_build.returncode == 0, r_build.stderr
    built = json.loads(r_build.stdout)
    assert built["revision"] == "r0001" and built["auto_mirrored"] is True

    r_verify = run("verify", "g1d_cli_hand", "draft")
    assert r_verify.returncode == 0, r_verify.stderr
    assert json.loads(r_verify.stdout)["ok"] is True

    r_promote = run("promote", "g1d_cli_hand", "draft", "-m", "go live")
    assert r_promote.returncode == 0, r_promote.stderr
    assert json.loads(r_promote.stdout)["active_revision"] == "r0001"

    r_env = run("env", "g1d_cli_hand", "active")
    assert r_env.returncode == 0, r_env.stderr
    assert json.loads(r_env.stdout)["OFW_ROBOT_OVERLAY"] == "g1d_cli_hand@r0001"

    r_list = run("list")
    assert r_list.returncode == 0, r_list.stderr
    assert [x["embodiment_id"] for x in json.loads(r_list.stdout)] == ["g1d_cli_hand"]


def test_readonly_parent_emb_dir_and_group_writable_state(tmp_path):
    """Build/promote/rollback must work when emb_dir itself is non-writable (root:root 0755 on gpu-node)."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_root_parent", local_owner="alice", local_sim_admins=["boss"])
    _make_single_hand_workspace(ws)
    emb_dir = emb_root / "g1d_root_parent"

    # Simulate root-owned 0755 emb_dir (owner & sim_admin cannot create files directly in emb_dir)
    os.chmod(emb_dir, 0o555)
    try:
        r1 = store.build_revision(
            emb_root, "g1d_root_parent", note="r1", allow_lfs_pointers=True, caller="alice", caller_uid=20001
        )
        r2 = store.build_revision(
            emb_root, "g1d_root_parent", note="r2", allow_lfs_pointers=True, caller="boss", caller_uid=20002
        )
        assert (r1["revision"], r2["revision"]) == ("r0001", "r0002")
        p1 = store.promote_revision(emb_root, "g1d_root_parent", "r0001", caller="alice", caller_uid=20001)
        p2 = store.promote_revision(emb_root, "g1d_root_parent", "draft", caller="boss", caller_uid=20002)
        rb = store.rollback_revision(emb_root, "g1d_root_parent", caller="alice", caller_uid=20001)
        assert (p1["active_revision"], p2["active_revision"], rb["active_revision"]) == ("r0001", "r0002", "r0001")

        # Shared lock, history, and config files must be group-writable (0664) under state/ & workspace/
        for f in (emb_dir / "state/.build.lock", emb_dir / "state/history.jsonl", ws / "embodiment.yaml"):
            assert (stat.S_IMODE(f.stat().st_mode) & 0o660) == 0o660
        assert not (emb_dir / ".build.lock").exists()
        assert not (emb_dir / "history.jsonl").exists()
        assert len(store.status_embodiment(emb_root, "g1d_root_parent")["history"]) == 5

        # Frozen revision dir must always get a PID-isolated temp USD dir (even for root)
        from env.robot_manager.robot_config._g1d_common import dexhand_usd_dir

        rev_dir = Path(r1["path"])
        usd_dir = Path(dexhand_usd_dir(rev_dir, "g1d_root_parent"))
        assert not usd_dir.is_relative_to(rev_dir)
    finally:
        os.chmod(emb_dir, 0o755)


def test_mimic_joints_omitted_axis_shared_dae_and_real_urdf_assembly(tmp_path):
    """Covers mimic joints, omitted <axis>, duplicate .dae visual+collision mirroring, and real Wuji/Inspire URDFs."""
    # 1. Single hand with mimic joint, omitted <axis> (default 1 0 0), and shared .dae in visual + collision
    ws = tmp_path / "ws_edge"
    (ws / "urdf/meshes").mkdir(parents=True)
    (ws / "urdf/meshes/finger.dae").write_text("<COLLADA/>", encoding="utf-8")
    (ws / "urdf/right_edge.urdf").write_text(
        """<?xml version="1.0"?>
<robot name="edge_hand">
  <link name="right_base">
    <visual><geometry><mesh filename="meshes/finger.dae"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/finger.dae"/></geometry></collision>
  </link>
  <link name="right_prox"/>
  <link name="right_dist"/>
  <joint name="right_act_j" type="revolute">
    <parent link="right_base"/>
    <child link="right_prox"/>
    <origin xyz="0 0.02 0.05" rpy="0 0 0"/>
    <limit lower="0" upper="1.5" effort="5" velocity="5"/>
  </joint>
  <joint name="right_mimic_j" type="revolute">
    <parent link="right_prox"/>
    <child link="right_dist"/>
    <origin xyz="0 0 0.03" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <mimic joint="right_act_j" multiplier="0.5" offset="0.1"/>
    <limit lower="0" upper="1.5" effort="5" velocity="5"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    dst = tmp_path / "out_edge"
    rep = assembler.assemble_embodiment("g1d_edge", ws, dst, allow_lfs_pointers=True)
    # Only the 1 actuated joint per hand counts in ee_dim (mimic excluded!)
    assert rep["ee_dim"] == [1, 1]
    assert rep["action_dimension"] == 16
    contract = json.loads((dst / "model_contract.json").read_text(encoding="utf-8"))
    assert contract["hands"]["left"]["joints"] == ["left_act_j"]
    assert contract["hands"]["left"]["mimic_joints"]["left_mimic_j"]["joint"] == "left_act_j"

    root = ET.parse(dst / "robot.urdf").getroot()
    # Omitted <axis> defaulted to (1,0,0) on right -> must mirror to (-1,0,0) on left with exact FK symmetry!
    l_act = root.find("joint[@name='left_act_j']")
    assert l_act.find("axis") is not None
    assert np.allclose([float(x) for x in l_act.find("axis").get("xyz").split()], [-1.0, 0.0, 0.0])
    poses = assembler.compute_fk(root, {"left_act_j": 0.6, "right_act_j": 0.6})
    l_rel = np.linalg.inv(poses["left_wrist_yaw_link"]) @ poses["left_dist"]
    r_rel = np.linalg.inv(poses["right_wrist_yaw_link"]) @ poses["right_dist"]
    assert np.allclose([l_rel[0, 3], l_rel[2, 3]], [r_rel[0, 3], r_rel[2, 3]], atol=1e-9)
    assert math.isclose(l_rel[1, 3], -r_rel[1, 3], abs_tol=1e-9)

    # Both <visual> and <collision> referencing the same .dae must be Y-scale negated!
    l_base = root.find("link[@name='left_base']")
    assert l_base.find("visual/geometry/mesh").get("scale") == "1 -1 1"
    assert l_base.find("collision/geometry/mesh").get("scale") == "1 -1 1"

    # 2. Real Inspire & Wuji full-robot URDFs from repo: mimic filtering + skipping flange leaf for hand_root
    import shutil

    for label, rel, want_ee, want_lroot in (
        ("inspire", "real2sim/robot/g1d_inspire_rh56dftp/robot.urdf", [6, 6], "left_inspire_base_link"),
        ("wuji", "real2sim/robot/g1d_wuji_hand2_1/robot.urdf", [20, 20], "l_mount"),
    ):
        src_urdf = ROOT / rel
        ws_real = tmp_path / f"ws_{label}"
        (ws_real / "urdf").mkdir(parents=True)
        shutil.copy(src_urdf, ws_real / "urdf/robot.urdf")
        shutil.copytree(src_urdf.parent / "meshes", ws_real / "urdf/meshes")
        out_real = tmp_path / f"out_{label}"
        r = assembler.assemble_embodiment(f"g1d_real_{label}", ws_real, out_real, allow_lfs_pointers=True)
        assert r["source_mode"] == "full_robot"
        assert r["ee_dim"] == want_ee
        c = json.loads((out_real / "model_contract.json").read_text(encoding="utf-8"))
        assert c["hands"]["left"]["root"] == want_lroot

    # 3. Real Wuji & Inspire preset alignment check: single right hand mirrored with preset matches real left hand
    for label, rel, preset, mount_r, check_link in (
        (
            "wuji",
            "real2sim/robot/g1d_wuji_hand2_1/robot.urdf",
            "wuji",
            "right_dexhand_mount",
            "l_index_finger_proximal",
        ),
        ("inspire", "real2sim/robot/g1d_inspire_rh56dftp/robot.urdf", "inspire", "right_inspire_mount", "left_index_1"),
    ):
        real_root = ET.parse(ROOT / rel).getroot()
        real_poses = assembler.compute_fk(real_root)
        r_root_link = real_root.find(f"joint[@name='{mount_r}']/child").get("link")
        sub_l, sub_j = assembler._subtree_from_link(real_root, r_root_link)
        keep_l = {r_root_link, *sub_l}
        keep_j = {j.get("name") for j in sub_j}
        hand_doc = ET.Element("robot", name=f"{label}_right")
        for el in real_root:
            if (el.tag == "link" and el.get("name") in keep_l) or (el.tag == "joint" and el.get("name") in keep_j):
                hand_doc.append(el)
        ws_s = tmp_path / f"ws_single_{label}"
        (ws_s / "urdf").mkdir(parents=True)
        ET.ElementTree(hand_doc).write(ws_s / f"urdf/right_{label}.urdf", encoding="utf-8", xml_declaration=True)
        shutil.copytree((ROOT / rel).parent / "meshes", ws_s / "urdf/meshes")
        (ws_s / "embodiment.yaml").write_text(f"mode: single_hand\npreset: {preset}\nhand_side: right\n")
        out_s = tmp_path / f"out_single_{label}"
        assembler.assemble_embodiment(f"g1d_single_{label}", ws_s, out_s, allow_lfs_pointers=True)
        built_poses = assembler.compute_fk(ET.parse(out_s / "robot.urdf").getroot())
        real_rel = np.linalg.inv(real_poses["left_wrist_yaw_link"]) @ real_poses[check_link]
        built_rel = np.linalg.inv(built_poses["left_wrist_yaw_link"]) @ built_poses[check_link]
        assert float(np.linalg.norm(real_rel[:3, 3] - built_rel[:3, 3])) < 0.005


def test_cas_hardlink_dedup_auto_prune_and_orphan_blob_gc(tmp_path):
    """Unchanged meshes hardlink into `_blobs/`, auto-prune protects active/draft/prev_active, and orphan blobs GC."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_gc_test", preset="wuji", local_owner="alice", local_sim_admins=["adm"])
    _make_single_hand_workspace(ws)

    # Build r0001 and r0002 with identical meshes -> must share exact inode via `_blobs/`
    r1 = store.build_revision(
        emb_root, "g1d_gc_test", note="v1", allow_lfs_pointers=True, keep_revisions=2, caller="alice", caller_uid=20001
    )
    r2 = store.build_revision(
        emb_root, "g1d_gc_test", note="v2", allow_lfs_pointers=True, keep_revisions=2, caller="alice", caller_uid=20001
    )
    p1 = Path(r1["path"]) / "meshes/right/palm.stl"
    p2 = Path(r2["path"]) / "meshes/right/palm.stl"
    assert (p1.stat().st_dev, p1.stat().st_ino) == (p2.stat().st_dev, p2.stat().st_ino)
    assert r2["dedup"]["dedup_files"] > 0
    assert r2["dedup"]["dedup_saved_bytes"] > 0
    assert r2["storage"]["dedup_saved_bytes"] > 0

    # Promote r0001 then r0002 so r0001 becomes previous_active and r0002 is active
    store.promote_revision(emb_root, "g1d_gc_test", "r0001", caller="alice", caller_uid=20001)
    store.promote_revision(emb_root, "g1d_gc_test", "r0002", caller="alice", caller_uid=20001)

    # Modify a mesh so r0003 creates a unique blob, then build r0004..r0006 with keep=2
    _write_ascii_stl(ws / "urdf/meshes/thumb.stl")
    (ws / "urdf/meshes/thumb.stl").write_text(
        (ws / "urdf/meshes/thumb.stl").read_text(encoding="utf-8") + "# unique r3\n", encoding="utf-8"
    )
    r3 = store.build_revision(
        emb_root, "g1d_gc_test", note="v3", allow_lfs_pointers=True, keep_revisions=2, caller="alice", caller_uid=20001
    )
    r3_thumb_sha = assembler.sha256_file(Path(r3["path"]) / "meshes/right/thumb.stl")
    r3_blob = emb_root / "g1d_gc_test/_blobs" / r3_thumb_sha[:2] / r3_thumb_sha
    assert r3_blob.is_file()

    # Revert thumb.stl and build r0004, r0005 -> r0003 falls outside keep=2 and is auto-pruned with its unique blob!
    _write_ascii_stl(ws / "urdf/meshes/thumb.stl")
    store.build_revision(
        emb_root, "g1d_gc_test", note="v4", allow_lfs_pointers=True, keep_revisions=2, caller="alice", caller_uid=20001
    )
    r5 = store.build_revision(
        emb_root, "g1d_gc_test", note="v5", allow_lfs_pointers=True, keep_revisions=2, caller="alice", caller_uid=20001
    )
    assert "r0003" in r5["pruned_revisions"]
    assert not (emb_root / "g1d_gc_test/revisions/r0003").exists()
    assert not r3_blob.exists(), "orphan blob from pruned r0003 must be reclaimed"

    # Protected revisions MUST survive: r0001 (previous_active), r0002 (active), r0004 & r0005 (recent-2 + draft)
    remaining = sorted(p.name for p in (emb_root / "g1d_gc_test/revisions").iterdir() if p.is_dir())
    assert remaining == ["r0001", "r0002", "r0004", "r0005"]

    # Pruning r0003 must NOT have unfrozen/made writable any surviving hardlinked mesh files!
    surviving_mesh = emb_root / "g1d_gc_test/revisions/r0002/meshes/right/palm.stl"
    assert (stat.S_IMODE(surviving_mesh.stat().st_mode) & 0o222) == 0
    assert store.verify_revision(emb_root, "g1d_gc_test", "active")["ok"] is True
    assert store.verify_revision(emb_root, "g1d_gc_test", "draft")["ok"] is True

    # Revision numbers stay strictly monotonic even after pruning
    r6 = store.build_revision(
        emb_root, "g1d_gc_test", note="v6", allow_lfs_pointers=True, keep_revisions=1, caller="alice", caller_uid=20001
    )
    assert r6["revision"] == "r0006"
    assert "r0004" in r6["pruned_revisions"] or "r0005" in r6["pruned_revisions"]

    # Unauthorized user cannot prune
    with pytest.raises(PermissionError, match="无权"):
        store.prune_revisions(emb_root, "g1d_gc_test", keep=0, caller="intruder", caller_uid=20099)


def test_size_guardrails_reject_oversized_mesh_cleanly(tmp_path):
    """Single-file and total-revision size limits reject oversized CAD meshes cleanly without leaking blobs."""
    emb_root = tmp_path / "embodiments"
    ws = store.init_workspace(emb_root, "g1d_size_test", local_owner="alice", local_sim_admins=[])
    _make_single_hand_workspace(ws)
    # Create a ~120 KiB ASCII STL and set a tiny limit (0.05 MiB) to test guardrail quickly
    big_stl = ws / "urdf/meshes/thumb.stl"
    big_stl.write_text("solid big\n" + ("# padding line 1234567890\n" * 5000) + "endsolid big\n", encoding="utf-8")

    with pytest.raises(ValueError, match="超过单文件上限"):
        store.build_revision(
            emb_root,
            "g1d_size_test",
            allow_lfs_pointers=True,
            max_file_mb=0.05,
            caller="alice",
            caller_uid=20001,
        )
    # No revision and no leaked blobs after rejected build
    assert list((emb_root / "g1d_size_test/revisions").iterdir()) == []
    assert list((emb_root / "g1d_size_test/_blobs").iterdir()) == []

    # Total revision size limit also rejects cleanly
    with pytest.raises(ValueError, match="单版本总大小"):
        store.build_revision(
            emb_root,
            "g1d_size_test",
            allow_lfs_pointers=True,
            max_file_mb=10.0,
            max_revision_mb=0.05,
            caller="alice",
            caller_uid=20001,
        )

    # `allow_large=True` overrides both limits cleanly
    ok = store.build_revision(
        emb_root,
        "g1d_size_test",
        allow_lfs_pointers=True,
        max_file_mb=0.05,
        max_revision_mb=0.05,
        allow_large=True,
        caller="alice",
        caller_uid=20001,
    )
    assert ok["ok"] is True and ok["revision"] == "r0001"


def test_cli_prune_and_disk_usage_display(tmp_path):
    """CLI `list`, `status`, and `prune --dry-run / --all` report disk usage and clean old revisions."""
    emb_root = tmp_path / "embodiments"
    cli = ROOT / "scripts/cluster/node/ofw-embodiment"
    if not cli.is_file():
        pytest.skip("optional cluster CLI wrapper not present")
    me, _ = store.current_caller()

    ws = store.init_workspace(emb_root, "g1d_cli_gc", local_owner=me, local_sim_admins=[])
    _make_single_hand_workspace(ws)

    for i in range(4):
        r = subprocess.run(
            [
                sys.executable,
                str(cli),
                "--root",
                str(emb_root),
                "build",
                "g1d_cli_gc",
                "--allow-lfs-pointers",
                "--no-prune",
                "-m",
                f"v{i + 1}",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"r000{i + 1}" in r.stdout

    lst = subprocess.run(
        [sys.executable, str(cli), "--root", str(emb_root), "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DISK" in lst.stdout and "g1d_cli_gc" in lst.stdout

    st = subprocess.run(
        [sys.executable, str(cli), "--root", str(emb_root), "status", "g1d_cli_gc"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "磁盘占用" in st.stdout and "硬链接去重节省" in st.stdout

    dry = subprocess.run(
        [
            sys.executable,
            str(cli),
            "--root",
            str(emb_root),
            "--json",
            "prune",
            "g1d_cli_gc",
            "--keep",
            "2",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_data = json.loads(dry.stdout)
    assert dry_data["dry_run"] is True
    assert dry_data["removed_revisions"] == ["r0001", "r0002"]
    assert (emb_root / "g1d_cli_gc/revisions/r0001").is_dir()  # dry-run did not delete

    real = subprocess.run(
        [sys.executable, str(cli), "--root", str(emb_root), "--json", "prune", "--all", "--keep", "2"],
        capture_output=True,
        text=True,
        check=True,
    )
    real_data = json.loads(real.stdout)
    assert real_data["removed_revisions_total"] == 2
    assert not (emb_root / "g1d_cli_gc/revisions/r0001").exists()
    assert (emb_root / "g1d_cli_gc/revisions/r0003").is_dir()
    assert (emb_root / "g1d_cli_gc/revisions/r0004").is_dir()
