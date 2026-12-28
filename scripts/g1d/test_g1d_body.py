"""CPU checks for the G1-D body (waist, lift, chassis): action keys <-> joints and the mobile URDF (no Isaac)."""

import os
from pathlib import Path
import re
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

from env.robot_manager.robot_class.g1d import BASE_LEAD, BASE_LEAD_IDEAL, G1DLeft
from env.robot_manager.robot_class.g1d_sysid import (
    G1D_BODY_IDEAL,
    G1D_BODY_SYSID,
    AxisResponseSim,
    expected_axis_displacement,
    resolve_body_sysid,
)
from env.robot_manager.robot_config import g1d_spec
from env.robot_manager.robot_config._g1d_trim import (
    BLACK_FACES,
    LIDAR,
    SCREW_PARTS,
    SCREWS,
    WINDOWS,
    bumper_mesh,
    lidar_mesh,
    panel_meshes,
    screw_mesh,
)
from scripts.g1d.build_asset import V4_URDF, mobile_urdf

ROOT = Path(__file__).resolve().parents[2]
DT = 1 / 300


def robot(mobile, *, body_sysid=True):
    r = G1DLeft.__new__(G1DLeft)  # body_state / body_targets read `mobile` and `body_sysid`
    r.mobile = mobile
    r.body_sysid = body_sysid
    r._base_response = {}
    return r


class BodyTests(unittest.TestCase):
    def test_tabletop_waist_and_lift_ideal(self):
        command = {"waist_joint_state": [0.3, 0.5], "lift_joint_state": [0.2]}
        pos, vel = robot(False, body_sysid=False).body_targets(command, np.zeros(4), np.zeros(4), DT)
        np.testing.assert_allclose(pos, [0.3, 0.5, 0.1, 0.1])  # torso_Joint (yaw), Yaw_Joint (pitch), two stages
        np.testing.assert_allclose(vel, 0)
        state = robot(False, body_sysid=False).body_state(pos, vel)
        self.assertEqual(state, {"waist_joint_state": [0.3, 0.5], "lift_joint_state": [0.2]})

    def test_tabletop_lift_rate_limited_and_anti_windup_in_sysid_mode(self):
        r = robot(False, body_sysid=True)
        command = {"waist_joint_state": [0.3, 0.5], "lift_joint_state": [0.2]}
        target = np.zeros(4)
        q = np.zeros(4)
        pos, vel = r.body_targets(command, target, q, DT)
        step_stage = G1D_BODY_SYSID.lift_max_speed * DT / 2.0
        np.testing.assert_allclose(pos, [0.3, 0.5, step_stage, step_stage])
        np.testing.assert_allclose(
            vel, [0.0, 0.0, G1D_BODY_SYSID.lift_max_speed / 2.0, G1D_BODY_SYSID.lift_max_speed / 2.0]
        )
        # Blocked column: target never leads measured height by more than lift_lead (1 cm)
        blocked_pos, _ = r.body_targets(command, np.array([0.0, 0.0, 0.05, 0.05]), np.zeros(4), DT)
        np.testing.assert_allclose(blocked_pos[2] + blocked_pos[3], G1D_BODY_SYSID.lift_lead)

    def test_chassis_drives_along_its_heading_ideal(self):
        target = np.array([0, 0, 0.1, 0.1, 0.0, 0.0, np.pi / 2])  # facing +y of the start frame
        command = {"waist_joint_state": [0, 0], "lift_joint_state": [0.2], "base_velocity": [1.0, 0.3]}
        pos, vel = robot(True, body_sysid=False).body_targets(command, target, target, DT)
        np.testing.assert_allclose(vel[4:], [0, 1.0, 0.3], atol=1e-12)
        np.testing.assert_allclose(pos[4:], target[4:] + vel[4:] * DT)
        state = robot(True, body_sysid=False).body_state(pos, vel)
        np.testing.assert_allclose(state["base_velocity"], [1.0, 0.3], atol=1e-5)  # chassis frame, yaw one step on
        np.testing.assert_allclose(state["base_pose"], pos[4:])

    def test_chassis_clips_to_official_limits_and_stalls_when_blocked_ideal(self):
        target = np.zeros(7)
        command = {"waist_joint_state": [0, 0], "lift_joint_state": [0], "base_velocity": [5.0, -2.0]}
        _, vel = robot(True, body_sysid=False).body_targets(command, target, target, DT)
        np.testing.assert_allclose(vel[4:], [1.5, 0, -0.6])
        blocked = robot(True, body_sysid=False).body_targets(command, target + [0, 0, 0, 0, 0.5, 0, 0], target, 1.0)[0]
        np.testing.assert_allclose(blocked[4:], target[4:] + [BASE_LEAD_IDEAL[0], 0, -BASE_LEAD_IDEAL[2]])

    def test_chassis_sysid_delay_asymmetric_slew_gain_and_reset(self):
        r = robot(True, body_sysid=True)
        target = np.zeros(7)
        # Linear dead time is 0.14 s (42 steps at 300 Hz); angular dead time is 0.10 s (30 steps).
        cmd = {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.0], "base_velocity": [1.0, 0.5]}
        vx_hist, vyaw_hist = [], []
        for _ in range(900):  # 3.0 s: exceeds 0.14 + 1.0/0.35 = 3.0 s ramp
            pos, vel = r.body_targets(cmd, target, target, DT, env_idx=0)
            target = pos.copy()
            yaw = target[6]
            vx_hist.append(vel[4] * np.cos(yaw) + vel[5] * np.sin(yaw))
            vyaw_hist.append(vel[6])
        self.assertEqual(vx_hist[41], 0.0)
        self.assertGreater(vx_hist[42], 0.0)
        self.assertEqual(vyaw_hist[29], 0.0)
        self.assertGreater(vyaw_hist[30], 0.0)
        # Steady-state gains: linear 1.0, angular 0.97
        self.assertAlmostEqual(vx_hist[-1], 1.0, delta=0.03)
        self.assertAlmostEqual(vyaw_hist[-1], 0.5 * 0.97, delta=0.005)
        # Braking decel (1.2 m/s^2) is much faster than acceleration (0.35 m/s^2)
        stop_cmd = {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.0], "base_velocity": [0.0, 0.0]}
        stop_vx = []
        for _ in range(360):  # 1.2 s (dead time 0.14 + decel 1.0/1.2 = 0.833 + lag)
            pos, vel = r.body_targets(stop_cmd, target, target, DT, env_idx=0)
            target = pos.copy()
            yaw = target[6]
            stop_vx.append(vel[4] * np.cos(yaw) + vel[5] * np.sin(yaw))
        self.assertLess(abs(stop_vx[-1]), 1e-3)
        # Reset clears delay queues and filter state cleanly
        r.reset_body_state()
        _, vel_after_reset = r.body_targets(cmd, np.zeros(7), np.zeros(7), DT, env_idx=0)
        np.testing.assert_allclose(vel_after_reset[4:], 0.0)

    def test_chassis_sysid_clips_to_official_limits_and_stalls_within_base_lead(self):
        r = robot(True, body_sysid=True)
        cmd = {"waist_joint_state": [0.0, 0.0], "lift_joint_state": [0.0], "base_velocity": [5.0, -2.0]}
        target = np.zeros(7)
        for _ in range(1500):  # 5 s: reaches full clipped steady state (1.5 m/s, -0.6 * 0.97 rad/s)
            pos, vel = r.body_targets(cmd, target, target, DT)
            target = pos.copy()
        self.assertAlmostEqual(float(np.hypot(vel[4], vel[5])), 1.5, delta=1e-3)
        self.assertAlmostEqual(float(vel[6]), -0.6 * G1D_BODY_SYSID.angular.gain, delta=1e-3)
        blocked, _ = r.body_targets(cmd, np.array([0, 0, 0, 0, 0.5, 0.5, -0.5]), np.zeros(7), DT)
        np.testing.assert_allclose(blocked[4:], [BASE_LEAD[0], BASE_LEAD[1], -BASE_LEAD[2]])

    def test_sysid_toggle_and_actuators_split_waist(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OFW_G1D_SYSID", None)
            os.environ.pop("UNITREE_SIM_ALIGN", None)
            self.assertTrue(resolve_body_sysid())
            self.assertFalse(resolve_body_sysid({"body_sysid": False}))
        with mock.patch.dict(os.environ, {"OFW_G1D_SYSID": "0"}, clear=False):
            self.assertFalse(resolve_body_sysid())
            self.assertTrue(resolve_body_sysid({"body_sysid": True}))  # YAML overrides env var
        sysid_act = g1d_spec.actuators(mobile=True, body_sysid=True)
        self.assertIn("waist_yaw", sysid_act)
        self.assertIn("waist_pitch", sysid_act)
        self.assertNotIn("waist", sysid_act)
        self.assertEqual(sysid_act["waist_yaw"].effort_limit_sim, 30.0)
        self.assertEqual(sysid_act["waist_yaw"].stiffness, 80.0)
        self.assertEqual(sysid_act["waist_yaw"].damping, 3.0)
        self.assertEqual(sysid_act["waist_pitch"].effort_limit_sim, 80.0)
        self.assertEqual(sysid_act["waist_pitch"].stiffness, 500.0)
        self.assertEqual(sysid_act["waist_pitch"].damping, 12.0)
        self.assertEqual(sysid_act["lift"].velocity_limit_sim, 1.0)
        self.assertEqual(sysid_act["lift"].stiffness, 1e5)
        ideal_act = g1d_spec.actuators(mobile=True, body_sysid=False)
        self.assertIn("waist", ideal_act)
        self.assertEqual(ideal_act["waist"].stiffness, G1D_BODY_IDEAL.waist_yaw_stiffness)
        self.assertAlmostEqual(ideal_act["lift"].velocity_limit_sim, 0.0765 / 2)
        # expected_axis_displacement matches AxisResponseSim integration
        sim = AxisResponseSim(G1D_BODY_SYSID.linear, dt=DT)
        manual = sum(sim.step(-0.3, DT) * DT for _ in range(600))
        self.assertAlmostEqual(expected_axis_displacement(-0.3, 2.0, G1D_BODY_SYSID.linear, dt=DT), manual, places=9)

    def test_wbc_arm_drives_cover_all_arm_joints_and_preserve_limits(self):
        arm_override = g1d_spec.WBC_ARM_DRIVES["arm"]
        self.assertEqual(set(arm_override), {"stiffness", "damping", "armature"})
        for field in ("stiffness", "damping", "armature"):
            mapping = arm_override[field]
            for jname in g1d_spec.ARM_JOINT_NAMES:
                matches = [pat for pat in mapping if re.fullmatch(pat, jname)]
                self.assertEqual(len(matches), 1, (field, jname, matches))
        base_arm = g1d_spec.actuators(mobile=True)["arm"]
        wbc_arm = base_arm.replace(**arm_override)
        self.assertEqual(wbc_arm.joint_names_expr, base_arm.joint_names_expr)
        self.assertEqual(wbc_arm.effort_limit_sim, base_arm.effort_limit_sim)
        self.assertEqual(wbc_arm.velocity_limit_sim, base_arm.velocity_limit_sim)
        for pat, arm_iner in wbc_arm.armature.items():
            if "wrist_(pitch|yaw)" in pat:
                self.assertAlmostEqual(wbc_arm.stiffness[pat], 16.7783, places=3)
                self.assertAlmostEqual(wbc_arm.damping[pat], 1.0681, places=3)
                self.assertAlmostEqual(arm_iner, 0.00425, places=6)
            else:
                self.assertAlmostEqual(wbc_arm.stiffness[pat], 14.2506, places=3)
                self.assertAlmostEqual(wbc_arm.damping[pat], 0.9072, places=3)
                self.assertAlmostEqual(arm_iner, 0.003609725, places=9)

    def test_mobile_urdf_puts_the_chassis_on_planar_joints(self):
        urdf = mobile_urdf(ET.parse(ROOT / "real2sim/robot/g1d_v4" / V4_URDF).getroot())
        joints = {j.get("name"): j for j in urdf.findall("joint")}
        chain = [
            (joints[n].find("parent").get("link"), joints[n].find("child").get("link"))
            for n in ("base_x_joint", "base_y_joint", "base_yaw_joint")
        ]
        self.assertEqual(
            chain, [("base_world", "base_x_link"), ("base_x_link", "base_y_link"), ("base_y_link", "AGV_link")]
        )
        children = {j.find("child").get("link") for j in urdf.findall("joint")}
        self.assertEqual({link.get("name") for link in urdf.findall("link")} - children, {"base_world"})
        for name in ("Left_Wheel_Link", "RIght_Wheel_Link"):
            self.assertIsNone(urdf.find(f"link[@name='{name}']/collision"))
        self.assertIsNotNone(urdf.find("link[@name='AGV_link']/collision"))

    def triangles(self, link):
        stl = (ROOT / f"real2sim/robot/g1d_v4/meshes/{link}.STL").read_bytes()
        if stl.startswith(b"version https://git-lfs"):
            self.skipTest(f"{link}.STL is an LFS pointer")
        n = int.from_bytes(stl[80:84], "little")
        rec = np.frombuffer(stl[84 : 84 + 50 * n], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        return rec["v"].astype(float)

    def test_black_faces_are_the_elbow_cap_and_forearm_ring(self):
        for side, inner in (("left", -1), ("right", 1)):
            c = self.triangles(f"{side}_shoulder_yaw_link").mean(1)
            cap = c[BLACK_FACES["shoulder_yaw_link"](c)]
            self.assertGreater(len(cap), 1000)
            self.assertTrue(np.all(inner * cap[:, 1] > 0))  # only the boss facing the torso
            self.assertGreater(inner * cap[:, 1].mean(), 0.035)  # it stands out of the 2.8 cm side face
            c = self.triangles(f"{side}_elbow_link").mean(1)
            ring = c[BLACK_FACES["elbow_link"](c)]
            self.assertGreater(len(ring), 100)
            self.assertLess(len(ring), len(c) / 2)

    def test_wrist_screws_sit_on_the_faces_the_head_camera_sees(self):
        for suffix, sides, centres, radius in SCREWS:
            for side in sides:
                parts = screw_mesh(self.triangles(f"{side}_{suffix}"), centres, radius)
                self.assertEqual(set(parts), set(SCREW_PARTS))
                heights = {}
                for name, (points, counts, indices, normals) in parts.items():
                    scale, lift, corners, lean = SCREW_PARTS[name]
                    ring = corners + 1
                    self.assertEqual(len(points), len(centres) * ring)  # every centre lands on the link
                    self.assertEqual(sum(counts), len(indices))
                    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
                    self.assertTrue(np.all(normals[::ring, 2] > 0.9))  # on the +z face, not a side wall
                    np.testing.assert_allclose(np.linalg.norm(points[1:ring] - points[0], axis=1), scale * radius)
                    top = 0.0285 if suffix == "wrist_pitch_link" else 0.0305
                    self.assertTrue(np.all((points[::ring, 2] > 0.02) & (points[::ring, 2] < top + 0.001)))
                    heights[name] = points[::ring, 2]
                self.assertTrue(
                    np.all(heights["hole"] < heights["head"]) and np.all(heights["head"] < heights["socket"])
                )

    def test_lidar_sits_on_the_chassis_in_front_of_the_column(self):
        points, counts, indices, normals = lidar_mesh()
        self.assertEqual(sum(counts), len(indices))
        self.assertEqual(set(indices.tolist()), set(range(len(points))))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        outward = np.einsum("ij,ij->i", normals[:, :2], points[:, :2] - LIDAR["base"][:2])
        self.assertTrue(np.all((outward > -1e-9) & (normals[:, 2] > -0.2)))  # out and up (the bulge's foot dips)
        lo, hi = points.min(0), points.max(0)
        top = self.triangles("AGV_link")[..., 2].max()
        self.assertAlmostEqual(lo[2], top - 0.0015, delta=1e-3)  # seated in the top face
        self.assertAlmostEqual(hi[2] - lo[2], 0.041)
        column = self.triangles("LZ_ot_Link")[..., 0].max()  # LZ_ot_Link sits on the chassis axis
        self.assertGreater(lo[0], column)
        self.assertLess(hi[0], 0.24)  # on the flat of the top face, short of its rounded front edge
        self.assertAlmostEqual(lo[1] + hi[1], 0.0)

    def test_bumper_stands_out_of_the_shell_to_the_official_length(self):
        points, counts, indices, normals = bumper_mesh()
        self.assertEqual(sum(counts), len(indices))
        self.assertEqual(set(indices.tolist()), set(range(len(points))))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        lo, hi = points.min(0), points.max(0)
        self.assertAlmostEqual(hi[0] - lo[0], 0.557, delta=0.005)  # official chassis length
        self.assertLess(hi[1] - lo[1], 0.525)  # within the official width (the wheel arches)
        shell = self.triangles("AGV_link")
        self.assertGreater(hi[0], shell[..., 0].max() + 0.005)
        self.assertLess(lo[2], shell[..., 2].min())  # down over the shell's lower edge
        self.assertLess(hi[2], -0.038 - 0.01)  # silver band below the front panel

    def test_front_panel_wraps_over_the_top_edge_and_carries_the_windows(self):
        shell = self.triangles("AGV_link")
        (points, counts, indices, normals), windows = panel_meshes(shell)
        self.assertEqual(sum(counts), len(indices))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        np.testing.assert_allclose([points[:, 1].min(), points[:, 1].max()], [-0.16, 0.16], atol=1e-3)
        centre = points[np.abs(points[:, 1]) < 1e-9]
        front, lip = centre[centre[:, 2] < 0.08], centre[centre[:, 2] > 0.0855]
        np.testing.assert_allclose(front[:, 0], 0.2725 + 0.0015, atol=5e-4)  # 1.5 mm off the front face
        self.assertAlmostEqual(front[:, 2].min(), -0.036)  # above the bumper (top at -0.057)
        self.assertLess(lip[:, 0].min(), 0.255)  # runs onto the top face
        self.assertLess(lip[:, 2].max(), 0.0855 + 0.002)
        wp, wc, wi, wn = windows
        self.assertEqual(len(wc), len(wi) // 3)
        self.assertEqual(len(wc), 2 * len(WINDOWS) * 4 * 8)  # mirrored, 8 points per rounded corner, fanned
        self.assertTrue(np.all(np.abs(wp[:, 1]) < 0.16) and np.all((wp[:, 2] > -0.036) & (wp[:, 2] < 0.08)))
        face = points[:65]  # the panel's lowest row, along its width
        self.assertTrue(np.all(wp[:, 0] > np.interp(wp[:, 1], face[:, 1], face[:, 0])))  # in front of the panel

    def test_bake_g1d_body_appearance_is_complete_idempotent_and_preserves_collisions(self):
        import sys
        import tempfile
        import types

        from env.robot_manager.robot_config._g1d_bake import (
            _read_binary_stl_records,
            bake_g1d_body_appearance,
            is_baked_g1d_appearance,
        )
        from env.robot_manager.robot_config._g1d_common import bind_g1d_body_material

        urdf_path = ROOT / "real2sim/robot/g1d_v4" / V4_URDF
        mesh_src = ROOT / "real2sim/robot/g1d_v4/meshes"
        if (mesh_src / "AGV_link.STL").read_bytes().startswith(b"version https://git-lfs"):
            self.skipTest("g1d_v4 meshes are LFS pointers")

        root = ET.parse(urdf_path).getroot()
        self.assertFalse(is_baked_g1d_appearance(root))
        orig_collisions = {
            link.get("name"): [ET.tostring(c) for c in link.findall("collision")] for link in root.findall("link")
        }
        orig_joints = [ET.tostring(j) for j in root.findall("joint")]

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            written = bake_g1d_body_appearance(root, out, fallback_mesh_dir=mesh_src)
            self.assertEqual(len(written), 24)
            self.assertTrue(is_baked_g1d_appearance(root))
            self.assertEqual(
                {
                    link.get("name"): [ET.tostring(c) for c in link.findall("collision")]
                    for link in root.findall("link")
                },
                orig_collisions,
            )
            self.assertEqual([ET.tostring(j) for j in root.findall("joint")], orig_joints)

            # Exact triangle partition for split arm links.
            for side in ("left", "right"):
                for suffix in ("elbow_link", "shoulder_yaw_link"):
                    lname = f"{side}_{suffix}"
                    orig_n = len(_read_binary_stl_records(mesh_src / f"{lname}.STL"))
                    metal_n = len(_read_binary_stl_records(out / f"meshes/g1d_trim/g1d_{lname}_metal.STL"))
                    black_n = len(_read_binary_stl_records(out / f"meshes/g1d_trim/g1d_{lname}_black.STL"))
                    self.assertEqual(metal_n + black_n, orig_n)
                    self.assertGreater(black_n, 0)

            # Idempotent re-baking yields identical visual counts and filenames.
            first_vis = {
                link.get("name"): [
                    (v.get("name"), v.find("geometry/mesh").get("filename"), v.find("material").get("name"))
                    for v in link.findall("visual")
                ]
                for link in root.findall("link")
            }
            bake_g1d_body_appearance(root, out, fallback_mesh_dir=mesh_src)
            second_vis = {
                link.get("name"): [
                    (v.get("name"), v.find("geometry/mesh").get("filename"), v.find("material").get("name"))
                    for v in link.findall("visual")
                ]
                for link in root.findall("link")
            }
            self.assertEqual(first_vis, second_vis)

            # Multi-visual USD binding honors per-visual baked `g1d_*` materials.
            class _FakePrim:
                def __init__(self, path, name, children=(), is_mesh=False):
                    self._path = path
                    self._name = name
                    self._children = list(children)
                    self._is_mesh = is_mesh
                    self.instanceable = True

                def GetPath(self):
                    return self._path

                def GetName(self):
                    return self._name

                def GetChildren(self):
                    return list(self._children)

                def IsA(self, _cls):
                    return self._is_mesh

                def SetInstanceable(self, val):
                    self.instanceable = val

            agv_urdf = root.find("link[@name='AGV_link']")
            mesh_prims = [
                _FakePrim(f"/World/robot/AGV_link/visuals/{v.get('name')}", v.get("name"), is_mesh=True)
                for v in agv_urdf.findall("visual")
            ]
            visuals_prim = _FakePrim("/World/robot/AGV_link/visuals", "visuals", children=mesh_prims)
            fake_pxr = types.ModuleType("pxr")
            fake_pxr.Usd = types.SimpleNamespace(PrimRange=lambda p: [p, *p.GetChildren()])
            fake_pxr.UsdGeom = types.SimpleNamespace(Mesh=object)
            orig_pxr = sys.modules.get("pxr")
            sys.modules["pxr"] = fake_pxr
            try:
                bound: dict[str, str] = {}
                created: list[str] = []
                mats = {
                    k: types.SimpleNamespace(func=lambda path, _cfg: created.append(path))
                    for k in ("metal", "black", "gloss_black", "rubber", "screw_steel")
                }
                sim_stub = types.SimpleNamespace(bind_visual_material=lambda p, m: bound.__setitem__(p, m))
                ok = bind_g1d_body_material(
                    "/World/robot",
                    visuals_prim,
                    "AGV_link",
                    materials_cfg=mats,
                    link_materials=g1d_spec.LINK_FINISHES,
                    cache={},
                    sim_utils_mod=sim_stub,
                    urdf_link=agv_urdf,
                )
                self.assertTrue(ok)
                self.assertEqual(bound["/World/robot/AGV_link/visuals/g1d_visual_metal"], "/World/robot/Looks/metal")
                self.assertEqual(
                    bound["/World/robot/AGV_link/visuals/g1d_visual_front_panel"], "/World/robot/Looks/gloss_black"
                )
                self.assertEqual(bound["/World/robot/AGV_link/visuals/g1d_visual_bumper"], "/World/robot/Looks/rubber")
                self.assertEqual(
                    bound["/World/robot/AGV_link/visuals/g1d_visual_lidar"], "/World/robot/Looks/gloss_black"
                )
            finally:
                if orig_pxr is None:
                    sys.modules.pop("pxr", None)
                else:
                    sys.modules["pxr"] = orig_pxr

    def test_all_in_repo_g1d_embodiments_share_identical_baked_trim(self):
        import hashlib
        import json

        from env.robot_manager.robot_config._g1d_bake import is_baked_g1d_appearance

        robots = (
            ("g1d_aurora_lite_ws", "g1d_aurora_lite_ws.urdf"),
            ("g1d_inspire_rh56dftp", "robot.urdf"),
            ("g1d_sharpa_wave", "robot.urdf"),
            ("g1d_sharpa_wave_w01_se", "robot.urdf"),
            ("g1d_wuji_hand2_1", "robot.urdf"),
            ("g1d_wuji_hand2_1_with_glove", "robot.urdf"),
            ("g1d_wuji_hand2_2", "robot.urdf"),
            ("g1d_wuji_hand2_2_with_glove", "robot.urdf"),
        )
        ref_trim_hashes = None
        for model, urdf_name in robots:
            d = ROOT / "real2sim/robot" / model
            urdf_path = d / urdf_name
            root = ET.parse(urdf_path).getroot()
            self.assertTrue(is_baked_g1d_appearance(root), f"{model} is missing baked G1-D appearance")
            manifest = json.loads((d / "sha256.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest[urdf_name], hashlib.sha256(urdf_path.read_bytes()).hexdigest(), model)
            trim_files = sorted((d / "meshes/g1d_trim").glob("*.STL"))
            self.assertEqual(len(trim_files), 24, model)
            trim_hashes = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in trim_files
                if not p.read_bytes().startswith(b"version https://git-lfs")
            }
            for p in trim_files:
                rel = p.relative_to(d).as_posix()
                self.assertIn(rel, manifest, f"{model} sha256.json missing {rel}")
                if not p.read_bytes().startswith(b"version https://git-lfs"):
                    self.assertEqual(manifest[rel], trim_hashes[p.name], f"{model}:{rel}")
            if len(trim_hashes) == 24:
                if ref_trim_hashes is None:
                    ref_trim_hashes = trim_hashes
                else:
                    self.assertEqual(trim_hashes, ref_trim_hashes, f"baked trim mismatch on {model}")


if __name__ == "__main__":
    unittest.main()
