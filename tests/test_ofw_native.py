"""Deep unit, edge-case, integration, and performance tests for src/ofw_native (Tracks 1 & 2)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dexhands import cpu_geometry as cg, kinematics as dex_kin  # noqa: E402
from scripts.g1d import affordance_dexhand as g1d_aff, scripted_demo as demo  # noqa: E402
from scripts.objects import affordance as obj_aff, affordance_dexhand as obj_aff_dex  # noqa: E402
from src import ofw_native  # noqa: E402

SHARPA_URDF = ROOT / "real2sim/robot/g1d_sharpa_wave/robot.urdf"
WUJI_URDF = ROOT / "real2sim/robot/g1d_wuji_hand2_1/robot.urdf"


def _xml_fk_reference(root: ET.Element, supplied: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Original pure-Python XML FK reference for exact numerical parity verification."""
    supplied = supplied or {}
    joints = {j.get("name"): j for j in root.findall("joint")}
    values: dict[str, float] = {}

    def value(name: str) -> float:
        if name in values:
            return values[name]
        mimic = joints[name].find("mimic")
        if mimic is not None:
            res = value(mimic.get("joint")) * float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0"))
        else:
            res = supplied.get(name, 0.0)
        values[name] = res
        return res

    children = {j.find("child").get("link") for j in joints.values()}
    roots = {link.get("name") for link in root.findall("link")} - children
    transforms = {roots.pop(): np.eye(4)}
    pending = list(joints.values())
    while pending:
        for joint in list(pending):
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in transforms:
                continue
            motion = np.eye(4)
            kind = joint.get("type")
            if kind != "fixed":
                axis = dex_kin.vector(joint.find("axis").get("xyz"), (1, 0, 0))
                q = value(joint.get("name"))
                if kind == "prismatic":
                    motion[:3, 3] = axis * q
                else:
                    motion[:3, :3] = dex_kin.rotation(axis, q)
            transforms[child] = transforms[parent] @ dex_kin.origin_transform(joint.find("origin")) @ motion
            pending.remove(joint)
    return transforms


def test_native_modules_built_and_loaded():
    assert ofw_native.HAS_NATIVE_KIN_GEOM is True
    bin_path = ofw_native.find_ofw_hash_bin()
    assert bin_path is not None and Path(bin_path).is_file()


def test_compiled_urdf_fk_exact_parity_and_speedup():
    assert SHARPA_URDF.is_file(), f"missing {SHARPA_URDF}"
    root = ET.parse(SHARPA_URDF).getroot()
    compiled = dex_kin.compile_urdf(root)
    rng = np.random.default_rng(42)

    q_dict = {name: float(rng.uniform(-0.6, 0.6)) for name in compiled.active_joint_names}
    ref = _xml_fk_reference(root, q_dict)
    got = compiled.fk(q_dict)
    assert set(ref.keys()) == set(got.keys())
    for link_name, mat_ref in ref.items():
        np.testing.assert_allclose(got[link_name], mat_ref, atol=1e-12)

    # Test with T_root_world (single 4x4 and batch B=32)
    t_root = np.eye(4)
    t_root[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.7]).as_matrix()
    t_root[:3, 3] = [0.5, -0.2, 0.8]
    got_w = compiled.fk(q_dict, t_root=t_root)
    for link_name, mat_ref in ref.items():
        np.testing.assert_allclose(got_w[link_name], t_root @ mat_ref, atol=1e-12)

    B = 32
    q_batch = rng.uniform(-0.5, 0.5, size=(B, compiled.num_active))
    t_roots = np.repeat(t_root[None, :, :], B, axis=0)
    batch_out = compiled.fk_batch(q_batch, t_root=t_roots)
    assert batch_out.shape == (B, compiled.num_links, 4, 4)
    for idx in (0, 15, 31):
        single = compiled.fk(dict(zip(compiled.active_joint_names, q_batch[idx])), t_root=t_root)
        for li, lname in enumerate(compiled.link_names):
            np.testing.assert_allclose(batch_out[idx, li], single[lname], atol=1e-12)

    # Empty batch edge case
    empty_out = compiled.fk_batch(np.zeros((0, compiled.num_active), dtype=np.float64))
    assert empty_out.shape == (0, compiled.num_links, 4, 4)

    # Speedup sanity: compiled FK must be substantially faster than raw XML FK
    t0 = time.perf_counter()
    for _ in range(10):
        _xml_fk_reference(root, q_dict)
    xml_dt = (time.perf_counter() - t0) / 10
    t1 = time.perf_counter()
    for _ in range(200):
        compiled.fk(q_dict)
    nat_dt = (time.perf_counter() - t1) / 200
    assert xml_dt / max(nat_dt, 1e-9) > 20.0, f"expected >20x FK speedup, got {xml_dt / nat_dt:.1f}x"


def test_compiled_urdf_error_cases():
    # Mimic cycle
    bad_mimic = ET.fromstring(
        """<robot name="r">
        <link name="a"/><link name="b"/><link name="c"/>
        <joint name="j1" type="revolute">
            <parent link="a"/><child link="b"/><axis xyz="0 0 1"/><mimic joint="j2"/>
        </joint>
        <joint name="j2" type="revolute">
            <parent link="b"/><child link="c"/><axis xyz="0 0 1"/><mimic joint="j1"/>
        </joint>
        </robot>"""
    )
    with pytest.raises(ValueError, match="Mimic cycle"):
        dex_kin.compile_urdf(bad_mimic)

    # Disconnected tree
    bad_disc = ET.fromstring(
        """<robot name="r">
        <link name="a"/><link name="b"/><link name="c"/>
        <joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>
        </robot>"""
    )
    with pytest.raises(ValueError, match="single root"):
        dex_kin.compile_urdf(bad_disc)


def test_native_dls_ik_batch_parity():
    assert WUJI_URDF.is_file(), f"missing {WUJI_URDF}"
    arm_joints = [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]
    urdf_root = ET.parse(WUJI_URDF).getroot()
    j_limits = {}
    for j in urdf_root.findall("joint"):
        lim = j.find("limit")
        if lim is not None:
            j_limits[j.get("name")] = (float(lim.get("lower", "-1.5")), float(lim.get("upper", "1.5")))
    ee_link = "left_wrist_yaw_link"
    chain = demo.urdf_chain(WUJI_URDF, ee_link, arm_joints, {})
    origins, axes, seg_q, fixed_ang = demo._pack_native_chain(chain)
    bounds = np.array([j_limits[n] for n in arm_joints], dtype=np.float64)
    compiled = dex_kin.compile_urdf(urdf_root)
    base_link = None
    for j in urdf_root.findall("joint"):
        if j.get("name") == arm_joints[0]:
            base_link = j.find("parent").get("link")
            break
    t_base = compiled.fk({})[base_link]
    rng = np.random.default_rng(123)
    B = 64
    q_trues = rng.uniform(bounds[:, 0] * 0.4, bounds[:, 1] * 0.4, size=(B, len(bounds)))
    t_pos = np.empty((B, 3))
    t_rot = np.empty((B, 3, 3))
    for i in range(B):
        T = compiled.fk(dict(zip(arm_joints, q_trues[i])))[ee_link]
        t_pos[i] = T[:3, 3]
        t_rot[i] = T[:3, :3]
    q_seeds = np.clip(q_trues + rng.normal(0.0, 0.12, size=q_trues.shape), bounds[:, 0], bounds[:, 1])

    t0 = time.perf_counter()
    q_out, perrs, rerrs = ofw_native.solve_dls_ik_batch(
        origins,
        axes,
        seg_q,
        fixed_ang,
        bounds[:, 0],
        bounds[:, 1],
        t_base,
        t_pos,
        t_rot,
        q_seeds,
        np.zeros(3),
        0,
        160,
        0.1,
        0.005,
        0.25,
        1e-4,
        1e-3,
        0.00075,
    )
    dt = time.perf_counter() - t0
    assert q_out.shape == (B, len(bounds))
    assert float(np.max(perrs)) < 1e-3
    assert float(np.max(rerrs)) < 0.5
    assert dt < 0.5, f"expected 64 batch IK solves in <0.5s, took {dt:.3f}s"

    # Error handling: out-of-range seg_q_idx
    with pytest.raises(ValueError):
        ofw_native.solve_dls_ik_batch(
            origins,
            axes,
            np.full(len(seg_q), 99, dtype=np.int32),
            fixed_ang,
            bounds[:, 0],
            bounds[:, 1],
            t_base,
            t_pos[:1],
            t_rot[:1],
            q_seeds[:1],
            np.zeros(3),
        )


def _make_box_mesh(hx=0.05, hy=0.04, hz=0.06):
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def test_bvh_mesh_exact_parity_with_numpy_and_edge_cases():
    verts, faces = _make_box_mesh()
    geom = obj_aff_dex.TriangleMeshGeom(vertices=verts, faces=faces)
    assert geom._bvh is not None

    rng = np.random.default_rng(7)
    pts = np.vstack(
        [
            rng.uniform(-0.15, 0.15, size=(300, 3)),
            np.array([[0.0, 0.0, 0.0], [0.05, 0.04, 0.06], [0.05, 0.0, 0.0], [0.10, 0.0, 0.0]]),
        ]
    )

    sd_nat, cp_nat, n_nat = geom.local_closest_points(pts)
    # Compare against pure-NumPy path by temporarily disabling _bvh
    object.__setattr__(geom, "_bvh", None)
    sd_py, cp_py, n_py = geom.local_closest_points(pts)

    np.testing.assert_allclose(sd_nat, sd_py, atol=1e-10)
    np.testing.assert_allclose(cp_nat, cp_py, atol=1e-10)
    np.testing.assert_allclose(n_nat, n_py, atol=1e-6)

    # Empty points & empty mesh edge cases
    empty_geom = obj_aff_dex.TriangleMeshGeom(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    sd_e, cp_e, n_e = empty_geom.local_closest_points(pts[:5])
    assert np.all(np.isinf(sd_e)) and cp_e.shape == (5, 3) and n_e.shape == (5, 3)

    d_empty, cp_empty = cg._points_to_triangles_dist(np.zeros((0, 3)), geom.tris)
    assert d_empty.shape == (0,) and cp_empty.shape == (0, 3)


def test_vectorized_binary_stl_loader(tmp_path):
    n_tris = 100
    header = b"\x00" * 80
    body = bytearray(header + struct.pack("<I", n_tris))
    expected_v = []
    for i in range(n_tris):
        v0 = (float(i), 0.1, 0.2)
        v1 = (float(i) + 1.0, 0.3, 0.4)
        v2 = (float(i), 1.0, 0.5)
        body += struct.pack("<12fH", 0.0, 0.0, 1.0, *v0, *v1, *v2, 0)
        expected_v.extend([v0, v1, v2])
    stl_path = tmp_path / "mesh.stl"
    stl_path.write_bytes(bytes(body))

    verts, faces = obj_aff.load_stl(stl_path)
    assert verts.shape == (n_tris * 3, 3)
    assert faces.shape == (n_tris, 3)
    np.testing.assert_allclose(verts, np.asarray(expected_v, dtype=np.float64), atol=1e-6)

    # Zero-triangle binary STL edge case
    zero_stl = tmp_path / "empty.stl"
    zero_stl.write_bytes(b"\x00" * 80 + struct.pack("<I", 0))
    v0, f0 = obj_aff.load_stl(zero_stl)
    assert v0.shape == (0, 3) and f0.shape == (0, 3)


def test_plan_grasps_lazy_ik_branch_and_bound():
    planner = g1d_aff.DexHandAffordancePlanner(hand="sharpa_wave", continuous_sym_samples=8)
    # Build synthetic affordance with 20 grasps across continuous symmetry (= 160 raw candidates)
    grasps = []
    for i in range(20):
        grasps.append(
            {
                "id": f"g{i:02d}",
                "hand_side": "left",
                "grasp_type": "power_cylindrical",
                "part_tag": "body",
                "width": 0.06,
                "score": round(0.95 - i * 0.03, 4),
                "verified": i < 5,
                "position": [0.0, 0.0, 0.02 + i * 0.002],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "wrist_position": [0.0, -0.08, 0.05 + i * 0.002],
                "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "preshape_qpos": [0.0] * 22,
                "target_qpos": [0.3] * 22,
            }
        )
    payload = {"scale_ref": 1.0, "symmetry": {"z_axis": "continuous"}, "grasps": {"sharpa_wave": grasps}}

    calls = 0

    def counting_ik(_p, _r, _gt, _w):
        nonlocal calls
        calls += 1
        return True, 0.02

    res = planner.plan_grasps(payload, [0.0, -0.35, 0.85], [1, 0, 0, 0], ik_filter=counting_ik, top_k=4)
    assert len(res) == 4
    # Branch-and-bound must avoid evaluating all 160 candidates!
    assert calls < 60, f"expected lazy IK early-stop (<60 calls out of 160), got {calls}"

    # Verify top scores match brute-force negative-penalty-safe pass
    neg_calls = 0

    def neg_pen_ik(_p, _r, _gt, _w):
        nonlocal neg_calls
        neg_calls += 1
        return True, -0.01

    res_neg = planner.plan_grasps(payload, [0.0, -0.35, 0.85], [1, 0, 0, 0], ik_filter=neg_pen_ik, top_k=4)
    assert len(res_neg) == 4
    assert neg_calls == 160  # negative penalty disables unsafe pruning


# ============================================================================
# Track 2: ofw-hash native CLI tests (sha256, verify, check-jpeg, pull-mirror, hardlink-tree)
# ============================================================================


def test_ofw_hash_sha256_verify_and_integration(tmp_path):
    bin_path = ofw_native.find_ofw_hash_bin()
    assert bin_path is not None

    # Create nested test dataset directory including empty file and unicode name
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "data").mkdir(parents=True)
    files = {
        "meta/info.json": b'{"total_episodes": 2}\n',
        "data/chunk_000.bin": os.urandom(256 * 1024),
        "data/empty.txt": b"",
        "data/中文文件.dat": b"hello openflywheel " * 512,
    }
    expected = {}
    for rel, content in files.items():
        p = ds / rel
        p.write_bytes(content)
        expected[rel] = hashlib.sha256(content).hexdigest()

    # 1. ofw-hash sha256 via audit.write_checksums integration
    from scripts.datagen import audit as dg_audit

    dg_audit.write_checksums(ds)
    manifest_path = ds / "sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == expected

    # 2. ofw-hash verify (clean pass)
    res_ok = ofw_native.native_verify_manifest(manifest_path, ds)
    assert res_ok is not None and res_ok["ok"] is True
    assert res_ok["missing"] == [] and res_ok["mismatched"] == []

    # 3. Tamper one file + delete one file -> must report both mismatch & missing
    (ds / "data/chunk_000.bin").write_bytes(b"corrupted")
    (ds / "data/empty.txt").unlink()
    res_bad = ofw_native.native_verify_manifest(manifest_path, ds)
    assert res_bad is not None and res_bad["ok"] is False
    assert "data/empty.txt" in res_bad["missing"]
    assert any((m.get("path") if isinstance(m, dict) else m) == "data/chunk_000.bin" for m in res_bad["mismatched"])

    # 4. Path traversal inside manifest must fail safely
    evil_manifest = tmp_path / "evil.json"
    evil_manifest.write_text(json.dumps({"../outside.txt": "0" * 64}), encoding="utf-8")
    res_evil = ofw_native.native_verify_manifest(evil_manifest, ds)
    assert res_evil is not None and res_evil["ok"] is False
    assert "../outside.txt" in res_evil["missing"]


def test_ofw_hash_check_jpeg(tmp_path):
    bin_path = ofw_native.find_ofw_hash_bin()
    assert bin_path is not None
    # Minimal structurally valid JPEG: SOI + APP0(len=4) + SOS(len=4) + data + EOI
    valid_jpg = b"\xff\xd8\xff\xe0\x00\x04AB\xff\xda\x00\x04CD\x11\x22\xff\xd9"
    trunc_jpg = b"\xff\xd8\xff\xe0\x00\x04AB\xff\xda\x00\x04CD\x11\x22"
    bad_soi = b"\x00\x00\xff\xd9"

    (tmp_path / "ok.jpg").write_bytes(valid_jpg)
    (tmp_path / "trunc.jpg").write_bytes(trunc_jpg)
    (tmp_path / "bad.jpeg").write_bytes(bad_soi)

    p_ok = subprocess.run([bin_path, "check-jpeg", "--json", str(tmp_path / "ok.jpg")], capture_output=True, text=True)
    assert p_ok.returncode == 0
    assert json.loads(p_ok.stdout)["ok"] is True

    p_all = subprocess.run([bin_path, "check-jpeg", "--json", str(tmp_path)], capture_output=True, text=True)
    assert p_all.returncode == 1
    doc = json.loads(p_all.stdout)
    assert doc["ok"] is False
    assert doc["checked"] == 3
    reasons = {Path(x["path"]).name: x["reason"] for x in doc["invalid"]}
    assert reasons["trunc.jpg"] == "missing_eoi"
    assert reasons["bad.jpeg"] == "missing_soi"


def test_ofw_hash_pull_mirror_hardlink_and_asset_client_integration(tmp_path):
    bin_path = ofw_native.find_ofw_hash_bin()
    assert bin_path is not None

    mirror = tmp_path / "mirror"
    blobs = tmp_path / "blobs"
    tree = tmp_path / "asset-tree"

    good_data = b"asset-blob-payload-" * 4096
    good_sha = hashlib.sha256(good_data).hexdigest()
    corrupt_sha = hashlib.sha256(b"expected-content").hexdigest()
    missing_sha = hashlib.sha256(b"never-uploaded").hexdigest()

    (mirror / "blobs" / good_sha[:2]).mkdir(parents=True)
    (mirror / "blobs" / good_sha[:2] / good_sha).write_bytes(good_data)
    (mirror / "blobs" / corrupt_sha[:2]).mkdir(parents=True, exist_ok=True)
    (mirror / "blobs" / corrupt_sha[:2] / corrupt_sha).write_bytes(b"tampered-bytes")

    # 1. Native pull-mirror
    res = ofw_native.native_pull_mirror(mirror, blobs, [good_sha, corrupt_sha, missing_sha])
    assert res is not None
    assert res["fetched"] == [good_sha]
    assert res["corrupt"] == [corrupt_sha]
    assert res["missing"] == [missing_sha]
    blob_file = blobs / good_sha[:2] / good_sha
    assert blob_file.read_bytes() == good_data
    assert (blob_file.stat().st_mode & 0o777) == 0o444
    # Corrupt blob must NOT leave partial files behind
    assert not (blobs / corrupt_sha[:2] / corrupt_sha).exists()

    # Second run sees good_sha as cached
    res2 = ofw_native.native_pull_mirror(mirror, blobs, [good_sha])
    assert res2["cached"] == [good_sha] and res2["fetched"] == []

    # 2. Hardlink tree materialization
    hl_manifest = tmp_path / "hl.json"
    hl_manifest.write_text(json.dumps({"Assets/Object/cup/00000/model.usd": good_sha}), encoding="utf-8")
    p_hl = subprocess.run(
        [
            bin_path,
            "hardlink-tree",
            "--blobs",
            str(blobs),
            "--manifest",
            str(hl_manifest),
            "--root",
            str(tree),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert p_hl.returncode == 0
    hl_doc = json.loads(p_hl.stdout)
    assert hl_doc["ok"] is True and hl_doc["linked"] == 1
    dst_file = tree / "Assets/Object/cup/00000/model.usd"
    assert dst_file.stat().st_ino == blob_file.stat().st_ino


def test_native_ik_non_unit_axis_and_bvh_degenerate_triangle():
    # Non-unit joint axis [0, 0, 2] must normalize in both FK and geometric Jacobian
    origins = np.array([np.eye(4)], dtype=np.float64)
    axes = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
    seg_q = np.array([0], dtype=np.int32)
    fixed = np.array([0.0], dtype=np.float64)
    qlo, qhi = np.array([-3.0]), np.array([3.0])
    tbase = np.eye(4)
    reach = np.array([1.0, 0.0, 0.0])
    ang = 0.7
    tpos = np.array([[np.cos(ang), np.sin(ang), 0.0]])
    trot = np.array([[[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]]])
    qseed = np.array([[0.0]])
    qs, pe, re = ofw_native.solve_dls_ik_batch(
        origins, axes, seg_q, fixed, qlo, qhi, tbase, tpos, trot, qseed, reach, 0, 20, 0.3, 0.01, 0.2, 1e-6, 1e-6, 0.0
    )
    assert abs(float(qs[0, 0]) - ang) < 1e-5
    assert float(pe[0]) < 1e-5 and float(re[0]) < 1e-3

    # Degenerate zero-area triangle with arbitrary huge normal must NOT pollute BVH outward pseudonormal
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2], [0, 0, 0]], dtype=np.int64)
    tris = v[f]
    norms = np.array([[0, 0, -1], [0, -1, 0], [1, 1, 1], [-1, 0, 0], [0, 0, 100]], dtype=np.float64)
    bvh = ofw_native.bvh_build(tris, norms)
    sd, _cp, _n = ofw_native.bvh_query(bvh, np.array([[0.0, 0.0, -0.1]]))
    assert float(sd[0]) > 0.09, f"degenerate triangle flipped outside point to inside: sd={sd[0]}"


def test_plan_grasps_non_transitive_dedup_exact_branch_and_bound():
    def _make_g(gid, x, score):
        return {
            "id": gid,
            "hand_side": "left",
            "grasp_type": "power_cylindrical",
            "part_tag": "body",
            "width": 0.06,
            "score": score,
            "verified": False,
            "position": [x, 0.0, 0.05],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "wrist_position": [x, 0.0, 0.05],
            "wrist_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "preshape_qpos": [0.0] * 22,
            "target_qpos": [0.3] * 22,
        }

    planner = g1d_aff.DexHandAffordancePlanner(hand="sharpa_wave")
    payload = {
        "scale_ref": 1.0,
        "symmetry": {"z_axis": "none"},
        "grasps": {
            "sharpa_wave": [
                _make_g("c1", 0.000, 1.00),
                _make_g("c2", 0.010, 0.90),
                _make_g("c3", 0.020, 0.85),
                _make_g("c4", 0.100, 0.55),
            ]
        },
    }
    penalties = {0.000: 0.40, 0.010: 0.00, 0.020: 0.00, 0.100: 0.00}

    def ik_filter(wp, _wr, _gt, _w):
        for k, v in penalties.items():
            if abs(float(wp[0]) - k) < 0.003:
                return True, v
        return True, 0.0

    res_bnb = planner.plan_grasps(
        payload,
        obj_pos=np.zeros(3),
        obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        hand_side="left",
        top_k=2,
        ik_filter=ik_filter,
    )
    res_exact = planner.plan_grasps(
        payload,
        obj_pos=np.zeros(3),
        obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        hand_side="left",
        top_k=10,
        ik_filter=ik_filter,
    )[:2]
    assert [g.grasp_id for g in res_bnb] == [g.grasp_id for g in res_exact] == ["c2", "c4"]


def test_ofw_hash_cli_robustness_and_progressive_jpeg(tmp_path):
    bin_path = ofw_native.find_ofw_hash_bin()
    assert bin_path is not None

    # 1. Invalid --workers must return exit 2 cleanly (never SIGABRT)
    p_bad = subprocess.run([bin_path, "sha256", "--workers", "abc", str(tmp_path)], capture_output=True, text=True)
    assert p_bad.returncode == 2

    # 2. Corrupt bytes after first SOS marker must be rejected even if ending in FF D9
    bad_prog = tmp_path / "corrupt_after_sos.jpg"
    bad_prog.write_bytes(b"\xff\xd8\xff\xda\x00\x06\x01\x02\x03\x04\x11\x22\xff\xc4\xff\x00GARBAGE\xff\xd9")
    p_bad_jpg = subprocess.run([bin_path, "check-jpeg", "--json", str(bad_prog)], capture_output=True, text=True)
    assert p_bad_jpg.returncode == 1
    assert json.loads(p_bad_jpg.stdout)["ok"] is False

    # 3. Valid multi-scan progressive JPEG (SOI + SOS1 + DHT + SOS2 + EOI) must pass
    good_prog = tmp_path / "valid_prog.jpg"
    good_prog.write_bytes(
        b"\xff\xd8"
        b"\xff\xda\x00\x06\x01\x02\x03\x04\x11\x22"
        b"\xff\xc4\x00\x04\xaa\xbb"
        b"\xff\xda\x00\x06\x01\x02\x03\x04\x33\x44"
        b"\xff\xd9"
    )
    p_good_jpg = subprocess.run([bin_path, "check-jpeg", "--json", str(good_prog)], capture_output=True, text=True)
    assert p_good_jpg.returncode == 0
    assert json.loads(p_good_jpg.stdout)["ok"] is True

    # 4. UTF-16 surrogate pair in manifest JSON filename + symlink escape rejection in verify
    emoji_name = "ok_\U0001f600.txt"
    (tmp_path / emoji_name).write_bytes(b"hello")
    emoji_sha = hashlib.sha256(b"hello").hexdigest()
    outside = tmp_path.parent / f"outside_{tmp_path.name}.txt"
    outside.write_bytes(b"secret")
    escape_link = tmp_path / "escape.txt"
    escape_link.symlink_to(outside)
    try:
        manifest = tmp_path / "m.json"
        # ensure_ascii=True emits \uD83D\uDE00 surrogate pair
        manifest.write_text(
            json.dumps({emoji_name: emoji_sha, "escape.txt": hashlib.sha256(b"secret").hexdigest()}, ensure_ascii=True),
            encoding="utf-8",
        )
        res = ofw_native.native_verify_manifest(manifest, tmp_path)
        assert res is not None
        assert res["ok"] is False
        assert res["missing"] == ["escape.txt"]  # symlink escape blocked, emoji filename verified OK
        assert res["mismatched"] == []
    finally:
        outside.unlink(missing_ok=True)
