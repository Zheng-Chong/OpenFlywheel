"""CPU checks for per-frame annotations (scripts/datagen/annotate.py):
python -m pytest scripts/datagen/test_annotate.py"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.datagen import annotate  # noqa: E402

K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
SIZE = 0.1


def cube_triangles(centre=(0.0, 0.0, 0.0), size=SIZE):
    """(12, 3, 3) triangles of an axis-aligned cube."""
    h = size / 2
    v = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)]) + np.asarray(centre)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([v[[a, b, c]] for a, b, c, d in quads] + [v[[a, c, d]] for a, b, c, d in quads])


def front_depth(z_front=1.0 - SIZE / 2, half=SIZE / 2, shape=(480, 640)):
    """Depth image of a camera at the origin looking +z (OpenCV) at the cube centred 1 m ahead: its front face."""
    depth = np.full(shape, np.inf)
    r = 500.0 * half / z_front
    depth[int(240 - r) : int(240 + r) + 1, int(320 - r) : int(320 + r) + 1] = z_front
    return depth


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.points, self.normals = annotate.sample_surface(cube_triangles((0, 0, 1.0)), seed=3)

    def test_project_centre_and_usd_camera_axes(self):
        uv, z = annotate.project(K, np.eye(4), [[0.0, 0.0, 1.0]])
        np.testing.assert_allclose(uv[0], [320, 240])
        self.assertAlmostEqual(z[0], 1.0)
        usd = annotate.USD_TO_CV  # a USD camera at the origin looks down -z with +y up
        uv, z = annotate.project(K, usd, [[0.0, 0.0, -1.0], [0.0, 0.1, -1.0]])
        self.assertTrue((z > 0).all())
        np.testing.assert_allclose(uv[0], [320, 240])
        self.assertLess(uv[1, 1], 240)  # world up is image up

    def test_boxes_of_a_cube_and_of_its_occluded_half(self):
        r = 500.0 * 0.05 / 0.95
        row = annotate.frame_boxes(K, np.eye(4), front_depth(), self.points, self.normals)
        np.testing.assert_allclose(row["bbox_visible"], [320 - r, 240 - r, 320 + r, 240 + r], atol=2.0)
        np.testing.assert_allclose(row["bbox_amodal"], row["bbox_visible"], atol=2.0)
        self.assertGreater(row["visible_ratio"], 0.95)
        z = self.points[:, 2]
        self.assertTrue(row["mask"][z < 0.95 + 1e-6].all())  # the front face
        self.assertFalse(row["mask"][z > 1.05 - 1e-6].any())  # the back face
        depth = front_depth()
        depth[:, :320] = 0.5  # something nearer hides the left half
        row = annotate.frame_boxes(K, np.eye(4), depth, self.points, self.normals)
        self.assertAlmostEqual(row["bbox_visible"][0], 320, delta=1.0)
        self.assertAlmostEqual(row["bbox_amodal"][0], 320 - r, delta=2.0)
        self.assertAlmostEqual(row["visible_ratio"], 0.5, delta=0.08)

    def test_hidden_object_has_no_visible_box(self):
        row = annotate.frame_boxes(K, np.eye(4), np.full((480, 640), 0.3), self.points, self.normals)
        self.assertTrue(np.isnan(row["bbox_visible"]).all())
        self.assertEqual(row["visible_ratio"], 0.0)

    def test_anchor_is_the_face_the_hand_comes_to(self):
        local, _ = annotate.sample_surface(cube_triangles(), seed=1)
        a = annotate.anchor(local, np.zeros(3), [1.0, 0.0, 0.0])  # moving +x: in from the -x side
        self.assertAlmostEqual(a[0], -SIZE / 2, places=6)
        self.assertLess(np.hypot(a[1], a[2]), annotate.ANCHOR_RADIUS + 1e-9)


def lift_episode(frames=20, rise_from=10, step=0.0125):
    """Poses (T, 7) of an object resting at z 0.8 that rises `step` per frame from `rise_from` on."""
    poses = np.tile([0.0, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0], (frames, 1))
    poses[rise_from:, 2] += step * np.arange(1, frames - rise_from + 1)
    return poses


def hand(points, jaw=0.3, rot=np.eye(3)):
    points = np.asarray(points, dtype=float)
    return dict(grasp_point=points, rot=np.tile(rot, (len(points), 1, 1)), jaw=np.full(len(points), jaw))


class GraspTests(unittest.TestCase):
    def setUp(self):
        self.local, _ = annotate.sample_surface(cube_triangles(), seed=2)
        self.poses = lift_episode()
        self.held = self.poses[:, :3] + [0.01, 0.0, 0.0]  # the pads round the middle, moving with the object
        self.away = np.tile([0.5, 0.0, 1.0], (len(self.poses), 1))

    def test_first_lifted_frame_with_a_hand_in_it(self):
        yaw = annotate.as_rot([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # the hand turned 90 deg about z
        g = annotate.find_grasp(self.poses, {"left": hand(self.away), "right": hand(self.held, rot=yaw)}, self.local)
        self.assertTrue(g["found"])
        self.assertEqual((g["arm"], g["frame"]), ("right", 11))  # 2.5 cm up at frame 11
        np.testing.assert_allclose(g["point_local"], [0.01, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(g["approach_local"], [0.0, 1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(g["closing_local"], [-1.0, 0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(g["jaw"], 0.3)

    def test_a_released_try_gives_way_to_the_grasp_that_lifts_it(self):
        poses = lift_episode(frames=30, rise_from=15)
        poses[5:9, 2] += 0.025  # a try lifts it 2.5 cm, then lets go
        try_hand = np.where(np.arange(30)[:, None] < 9, poses[:, :3], self.away[0])
        lift_hand = np.where(np.arange(30)[:, None] >= 15, poses[:, :3], self.away[0])
        g = annotate.find_grasp(poses, {"left": hand(try_hand), "right": hand(lift_hand)}, self.local)
        self.assertEqual((g["arm"], g["frame"]), ("right", 16))

    def test_no_grasp_without_a_lift_or_with_a_shut_jaw(self):
        still = np.tile(self.poses[0], (len(self.poses), 1))
        g = annotate.find_grasp(still, {"right": hand(still[:, :3])}, self.local)
        self.assertEqual((g["found"], g["arm"], g["frame"]), (False, "", -1))
        self.assertTrue(np.isnan(g["point_local"]).all())
        g = annotate.find_grasp(self.poses, {"right": hand(self.held, jaw=0.01)}, self.local)
        self.assertFalse(g["found"])
        g = annotate.find_grasp(self.poses, {"right": hand(self.away)}, self.local)
        self.assertFalse(g["found"])

    def test_point_track_projects_and_tests_the_point(self):
        points = np.asarray(self.local)
        a_local = np.array([0.0, 0.0, SIZE / 2])  # the top face's centre
        world_from_cam = np.eye(4)
        world_from_cam[:3, :3] = annotate.as_rot([0.0, 1.0, 0.0, 0.0])  # looking down -z, image v along -y
        world_from_cam[:3, 3] = [0.0, 0.5, 1.5]
        n = len(self.poses)
        mask = np.zeros((n, len(points)), bool)
        mask[:, points[:, 2] > SIZE / 2 - 1e-6] = True  # the top face is seen
        mask[5:, :] = False  # hidden from frame 5
        cam = np.tile(K, (n, 1, 1)), np.tile(world_from_cam, (n, 1, 1)), mask
        point, visible = annotate.point_track(self.poses, *cam, points, a_local)
        np.testing.assert_allclose(point[0], [320, 240], atol=1e-6)
        self.assertEqual(visible.tolist(), [True] * 5 + [False] * (n - 5))
        behind = self.poses.copy()
        behind[:, 2] = 2.0  # above the camera: behind it
        self.assertTrue(np.isnan(annotate.point_track(behind, *cam, points, a_local)[0]).all())
        point, visible = annotate.point_track(self.poses, *cam, points, np.full(3, np.nan))
        self.assertTrue(np.isnan(point).all() and not visible.any())


def down_camera(height=1.5):
    """(K, USD extrinsic) of a camera above (0, 0.5) looking straight down."""
    world_from_cam = np.eye(4)
    world_from_cam[:3, :3] = annotate.as_rot([0.0, 1.0, 0.0, 0.0])
    world_from_cam[:3, 3] = [0.0, 0.5, height]
    return K, world_from_cam @ annotate.USD_TO_CV


class FakeScene:
    """An env whose object `cup` follows `poses`, both hands follow `hands`, frame `t` advanced by the test."""

    def __init__(self, poses, hands):
        self.t, self.poses, self.hand_paths = 0, poses, hands
        lm = SimpleNamespace(get_instance_pose=lambda env, label: (self.poses[self.t, :3], self.poses[self.t, 3:]))
        self.scene_manager = SimpleNamespace(env_origins=np.zeros((1, 3)), layout_manager=lm)

    def recorder(self, labels, cameras, seed=0):
        """annotate.Recorder on this scene: a cube at the object's start, the hands reading `hands`."""
        hands = {side: (lambda p=p: (p[self.t], np.eye(3), 0.3)) for side, p in self.hand_paths.items()}
        with (
            patch.object(annotate, "stage_triangles", lambda env, label: cube_triangles(self.poses[0, :3])),
            patch.object(annotate, "hands_from_env", lambda env: hands),
        ):
            return annotate.Recorder(self, labels, cameras, seed=seed)

    def obs(self):
        k, ext = down_camera()
        cam = dict(depth=np.full((480, 640, 1), 10.0, np.float32), intrinsic_matrix=k, extrinsic_matrix=ext)
        return dict(vision={"cam_head": cam, "cam_left_wrist": dict(cam)})


class RecorderTests(unittest.TestCase):
    def run_episode(self, frames=12):
        poses = lift_episode(frames, rise_from=6)
        scene = FakeScene(poses, {"right": poses[:, :3] + [0.01, 0, 0], "left": np.tile([0.5, 0, 1.0], (frames, 1))})
        rec = scene.recorder(["cup"], ["cam_head", "cam_left_wrist"], seed=4)
        for t in range(frames):
            scene.t = t
            rec.observe(scene.obs())
        self.matrices = rec.camera_matrices()
        return rec.finish()

    def test_finish_writes_aligned_annotations_and_the_grasp(self):
        out, summary = self.run_episode()
        self.assertEqual(out["schema"], annotate.SCHEMA)
        self.assertFalse([key for key in out if key.startswith("camera/")])
        self.assertEqual(set(self.matrices), {"cam_head", "cam_left_wrist"})
        head = self.matrices["cam_head"]
        np.testing.assert_array_equal(head["intrinsic_matrix"], K)
        self.assertEqual(head["extrinsic_matrices"].shape, (12, 4, 4))
        np.testing.assert_allclose(head["extrinsic_matrices"][0], down_camera()[1])
        self.assertEqual(out["hand/right/quat_wxyz"].shape, (12, 4))
        self.assertEqual(out["cup/pose"].shape, (12, 7))
        self.assertEqual(out["cup/surface_points_local"].shape, (annotate.SURFACE_POINTS, 3))
        for cam in ("cam_head", "cam_left_wrist"):
            self.assertEqual(out[f"cup/{cam}/bbox_visible"].shape, (12, 4))
            self.assertEqual(out[f"cup/{cam}/point"].shape, (12, 2))
            self.assertEqual(out[f"cup/{cam}/point_visible"].dtype, bool)
        self.assertTrue(np.isfinite(out["cup/cam_head/bbox_visible"]).all())
        # the box follows the object toward the camera: it grows
        width = out["cup/cam_head/bbox_amodal"][:, 2] - out["cup/cam_head/bbox_amodal"][:, 0]
        self.assertGreater(width[-1], width[0])
        self.assertEqual((out["cup/grasp/found"], out["cup/grasp/arm"], out["cup/grasp/frame"]), (True, "right", 7))
        # the hand's x (its approach) is world +x here: the anchor is on the cube's -x face
        self.assertAlmostEqual(float(out["cup/grasp/anchor_local"][0]), -SIZE / 2, places=5)
        self.assertTrue(np.isfinite(out["cup/cam_head/point"]).all())
        self.assertEqual(summary["grasp"], {"cup": {"found": True, "arm": "right", "frame": 7}})
        self.assertEqual(set(summary["point_visible_share"]["cup"]), {"cam_head", "cam_left_wrist"})
        json.dumps(summary)

    def test_overlay_draws_every_nth_frame_of_every_camera(self):
        import tempfile

        import cv2
        import h5py

        out, _ = self.run_episode()
        jpeg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_000000.hdf5"
            with h5py.File(path, "w") as f:
                for cam in ("cam_head", "cam_left_wrist"):
                    f[f"vision/{cam}/colors"] = np.asarray([jpeg] * 12, dtype=f"S{len(jpeg)}")
                for key, value in out.items():
                    f[f"annotations/{key}"] = value
            written = annotate.overlay(path, Path(tmp) / "overlay", every=5)
            self.assertEqual(
                sorted(p.name for p in written)[:3], ["cam_head_0000.jpg", "cam_head_0005.jpg", "cam_head_0010.jpg"]
            )
            self.assertEqual(len(written), 6)
            img = cv2.imread(str(written[0]))
            self.assertGreater(int(img[..., 1].max()), 200)  # a green box was drawn

    def test_observation_without_depth_is_refused(self):
        poses = lift_episode(3)
        rec = FakeScene(poses, {}).recorder(["cup"], ["cam_head"])
        obs = FakeScene(poses, {}).obs()
        del obs["vision"]["cam_head"]["depth"]
        with self.assertRaisesRegex(KeyError, "--annotate"):
            rec.observe(obs)


if __name__ == "__main__":
    unittest.main()
