"""Per-frame target boxes and grasp points for any collection (scripts/datagen/collect.py --annotate [labels]):
for every recorded frame and camera, each labelled object's box as the camera sees it, and the point where the
episode's hand actually took it, written under annotations/ of the episode's HDF5 (scripts/datagen/CONTRACT.md).

Per frame (the observation the images are taken from, before the frame's action) and camera:
    bbox_visible   the box of the object's surface samples the camera sees (inside the image, not behind what the
                   depth image shows there: VISIBLE_TOL), NaN when none is
    bbox_amodal    the box of all its samples in front of the camera (occluded or not, may leave the image)
    visible_ratio  the share of its samples facing the camera and in front of it that are seen
    point          the grasp point (below) in the image, NaN when it is behind the camera
    point_visible  whether a surface sample within POINT_RADIUS of it is seen
The camera matrices go to vision/<camera>/intrinsic_matrix and extrinsic_matrices, as collect.py's depth recording
writes them (camera_matrices(): USD axes, so the world-from-camera pose in OpenCV axes is extrinsic @ USD_TO_CV).
Pixels are (u, v) of the image (u right, v down, centre of the top-left pixel at 0.5, 0.5); the world is the env's
frame (the extrinsics' world less the env origin, which is 0 for collect.py's single env). The object's surface
samples (SURFACE_POINTS, area-weighted on its rendered meshes, seeded by the layout) are kept in its own frame (its
start pose), so any frame's samples are its pose applied to them.

The grasp is found after the episode, from what the hands did, whatever the expert. The object is held in a frame
where it is LIFT_MIN above its start with a hand's pad midpoint (scripted_demo.Arm.grasp_point) inside its box grown
by HOLD_DIST and that jaw not shut empty (JAW_EMPTY); the grasp is the first frame of the last stretch of held frames,
so an expert that lets go after a short test lift, or drops the object, and grasps again is credited with the grasp
that ended up holding it. There, in the object's frame: the pad midpoint, the hand's x axis
(the approach: along the fingers) and y axis (the jaw's closing axis), and the jaw opening (0 shut .. 1 open). The
point is where the incoming hand meets the object (anchor()): the pad midpoint lies inside it, the anchor on the
surface the cameras see. No such frame: found False and the point NaN in every frame.

Check an episode by eye (repo root): python scripts/datagen/annotate.py overlay EPISODE.hdf5 --out DIR [--every 10]
"""

import argparse
from pathlib import Path

import numpy as np

SCHEMA = "ofw_annotations_v1"
USD_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # USD camera (-z forward, +y up) -> OpenCV (+z forward, +y down)
SURFACE_POINTS = 2048
VISIBLE_TOL = (0.008, 0.02)  # m, share of the depth: a sample is seen when the depth image is no nearer than this
ANCHOR_RADIUS = 0.012  # m: anchor() looks for surface samples this near the approach line
POINT_RADIUS = 0.012  # m: the surface samples round the point that decide whether it is seen
LIFT_MIN = 0.02  # m above the object's start
HOLD_DIST = 0.03  # m: the pad midpoint within the object's box grown by this
JAW_EMPTY = 0.04  # jaw opening below which it holds nothing (scripted_demo.GRASP_EMPTY)


def as_rot(quat_wxyz):
    """3x3 rotation of a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=float).reshape(4) / np.linalg.norm(quat_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def as_quat(rot):
    """(w, x, y, z) of a 3x3 rotation."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(np.asarray(rot, dtype=float)).as_quat()
    return np.array([w, x, y, z])


def to_world(pose, local):
    """Points (n, 3) of the object frame at `pose` (x, y, z, qw, qx, qy, qz) in the world."""
    pose = np.asarray(pose, dtype=float).reshape(7)
    return np.asarray(local, dtype=float).reshape(-1, 3) @ as_rot(pose[3:]).T + pose[:3]


def to_local(pose, world):
    pose = np.asarray(pose, dtype=float).reshape(7)
    return (np.asarray(world, dtype=float).reshape(-1, 3) - pose[:3]) @ as_rot(pose[3:])


def fan(counts, indices):
    """(m, 3) vertex indices of the triangle fans of polygon faces (USD faceVertexCounts / faceVertexIndices)."""
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    tris = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), tris)
    k = np.arange(len(face)) - np.repeat(np.cumsum(tris) - tris, tris)  # the triangle's place in its face's fan
    s = np.r_[0, np.cumsum(counts)[:-1]][face]
    return np.stack([indices[s], indices[s + k + 1], indices[s + k + 2]], axis=1)


def sample_surface(triangles, n=SURFACE_POINTS, seed=0):
    """(points (n, 3), unit outward-ish normals (n, 3)) area-weighted on `triangles` (m, 3, 3); normals follow the
    winding and are flipped to point away from the mesh centre where the winding disagrees with it."""
    tri = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    keep = area > 1e-12
    tri, cross, area = tri[keep], cross[keep], area[keep]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tri), size=n, p=area / area.sum())
    a, b = rng.random((2, n))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tri[idx]
    pts = t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])
    nrm = cross[idx] / area[idx, None]
    centre = tri.reshape(-1, 3).mean(0)
    out = np.einsum("ij,ij->i", nrm, pts - centre) < 0
    nrm[out] *= -1
    return pts, nrm


def project(K, world_from_cam, points):
    """(pixels (n, 2), depth along the optical axis (n,)) of world points; `world_from_cam` in OpenCV axes."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    cam = (pts - world_from_cam[:3, 3]) @ world_from_cam[:3, :3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (cam @ np.asarray(K, dtype=float).T)[:, :2] / z[:, None]
    return uv, z


def seen(uv, z, depth, tol=VISIBLE_TOL):
    """Which projected points the camera sees: in front, inside the image and not behind what the depth image
    (distance to the image plane, m, H x W) shows there."""
    depth = np.asarray(depth, dtype=float)
    h, w = depth.shape[:2]
    ok = (z > 1e-3) & np.isfinite(uv).all(1)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    out = np.zeros(len(z), dtype=bool)
    if ok.any():
        u = np.clip(uv[ok, 0].astype(int), 0, w - 1)
        v = np.clip(uv[ok, 1].astype(int), 0, h - 1)
        d = depth[v, u]
        out[ok] = np.isfinite(d) & (d >= z[ok] - (tol[0] + tol[1] * z[ok]))
    return out


def box(uv):
    """(u0, v0, u1, v1) of pixels, NaN when there are none."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    if not len(uv):
        return np.full(4, np.nan)
    return np.r_[uv.min(0), uv.max(0)]


def frame_boxes(K, world_from_cam, depth, points, normals):
    """One camera's boxes of one object in one frame (module docstring); world points and normals; `mask` says which
    points are seen."""
    uv, z = project(K, world_from_cam, points)
    mask = seen(uv, z, depth)
    front = z > 1e-3
    facing = (np.einsum("ij,ij->i", normals, world_from_cam[:3, 3] - points) > 0) & front
    return dict(
        bbox_visible=box(uv[mask]),
        bbox_amodal=box(uv[front]),
        visible_ratio=float(mask[facing].mean()) if facing.any() else 0.0,
        mask=mask,
    )


def anchor(points, grasp, approach, radius=ANCHOR_RADIUS):
    """Where the incoming hand meets the object (3,): of the surface `points` within `radius` of the line through the
    grasp point along the approach and short of it, the one furthest back toward the hand; else the sample nearest
    the grasp point."""
    points, grasp = np.asarray(points, dtype=float), np.asarray(grasp, dtype=float)
    rel = points - grasp
    approach = np.asarray(approach, dtype=float) / np.linalg.norm(approach)
    along = rel @ approach
    off = np.linalg.norm(rel - along[:, None] * approach, axis=1)
    near = np.flatnonzero((off <= radius) & (along <= 0.0))
    if len(near):
        return points[near[np.argmin(along[near])]]
    return points[np.argmin(np.linalg.norm(rel, axis=1))]


def no_grasp():
    nan = np.full(3, np.nan)
    return dict(found=False, arm="", frame=-1, point_local=nan, approach_local=nan, closing_local=nan, jaw=np.nan)


def find_grasp(poses, hands, points_local):
    """The episode's grasp of an object: the first frame of its last held stretch (module docstring). `poses` (T, 7)
    its pose per frame; `hands` {side: {grasp_point (T, 3), rot (T, 3, 3), jaw (T,)}}; `points_local` its surface
    samples in its frame."""
    poses = np.asarray(poses, dtype=float)
    points_local = np.asarray(points_local, dtype=float)
    lo, hi = points_local.min(0) - HOLD_DIST, points_local.max(0) + HOLD_DIST
    held = {}
    for t in np.flatnonzero(poses[:, 2] - poses[0, 2] >= LIFT_MIN):
        for side, hand in sorted(hands.items()):
            local = to_local(poses[t], hand["grasp_point"][t])[0]
            if hand["jaw"][t] < JAW_EMPTY or (local < lo).any() or (local > hi).any():
                continue
            gap = np.linalg.norm(points_local - local, axis=1).min()
            if t not in held or gap < held[t][0]:
                held[t] = gap, side, local
    if not held:
        return no_grasp()
    t = max(held)
    while t - 1 in held:
        t -= 1
    _, side, local = held[t]
    rot = as_rot(poses[t, 3:]).T @ np.asarray(hands[side]["rot"][t], dtype=float)
    return dict(
        found=True,
        arm=side,
        frame=int(t),
        point_local=local,
        approach_local=rot[:, 0],
        closing_local=rot[:, 1],
        jaw=float(hands[side]["jaw"][t]),
    )


def point_track(poses, K, world_from_cam, mask, points_local, anchor_local):
    """(pixels (T, 2), seen (T,)) in one camera of the object-frame point `anchor_local` (NaN: none) over the object's
    `poses`, with that camera's per-frame `K`, `world_from_cam` and `mask` of the seen surface samples."""
    n = len(poses)
    point, visible = np.full((n, 2), np.nan), np.zeros(n, bool)
    if not np.isfinite(anchor_local).all():
        return point, visible
    near = np.linalg.norm(points_local - anchor_local, axis=1) <= POINT_RADIUS
    for t in range(n):
        uv, z = project(K[t], world_from_cam[t], to_world(poses[t], anchor_local))
        if z[0] > 1e-3:
            point[t] = uv[0]
        visible[t] = mask[t][near].any()
    return point, visible


def as_np(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value, dtype=float)


def _backend_triangles(env, rec):
    """Extract (m, 3, 3) env-frame triangles from a non-Kit backend object without importing omni.usd."""
    scene_mgr = getattr(env, "scene_manager", None)
    obj = None
    if scene_mgr is not None and hasattr(scene_mgr, "get_objects"):
        for col_attr in ("_rigid_and_dynamic_objects", "_articulation_objects", "_geometry_objects"):
            cols = getattr(scene_mgr, col_attr, None)
            if not cols or not isinstance(cols, list) or not isinstance(cols[0], dict):
                continue
            for candidate in cols[0].values():
                if getattr(candidate, "prim_path", None) == rec.get("prim_path"):
                    obj = candidate
                    break
            if obj is not None:
                break
    if obj is None:
        return np.zeros((0, 3, 3))
    origin = as_np(env.scene_manager.env_origins[0])[:3]
    if hasattr(obj, "sample_mesh_triangles"):
        tris = np.asarray(obj.sample_mesh_triangles(), dtype=float)
        return tris - origin if tris.size else np.zeros((0, 3, 3))
    if hasattr(obj, "sample_mesh_vertices"):
        pts_world, _pts_local, _pos, _ori = obj.sample_mesh_vertices()
        pts = np.asarray(pts_world, dtype=float)
        if pts.ndim == 2 and len(pts) >= 3:
            pts = pts - origin
            n_tri = len(pts) // 3
            return pts[: n_tri * 3].reshape(n_tri, 3, 3)
    return np.zeros((0, 3, 3))


def stage_triangles(env, label):
    """(m, 3, 3) triangles (env frame) of the rendered meshes under `label`'s prim on the live stage."""
    from env import sim_backend

    lm = env.scene_manager.layout_manager
    records = [r for recs in lm.object_records_by_type.values() for r in recs.layout_records_by_env[0]]
    rec = next((r for r in records if r.get("label") == label), None)
    if rec is None:
        raise KeyError(f"--annotate: no object labelled {label!r} in the layout")
    if not sim_backend.uses_kit():
        return _backend_triangles(env, rec)
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
    except ImportError:
        return _backend_triangles(env, rec)

    stage = omni.usd.get_context().get_stage()
    cache, out = UsdGeom.XformCache(), []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(rec["prim_path"]), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts, counts = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get()
        if not pts or not counts:
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), dtype=float)  # row vectors: p @ m
        world = np.asarray(pts, dtype=float) @ m[:3, :3] + m[3, :3]
        out.append(world[fan(counts, mesh.GetFaceVertexIndicesAttr().Get())])
    origin = as_np(env.scene_manager.env_origins[0])[:3]
    return np.concatenate(out) - origin if out else np.zeros((0, 3, 3))


def hands_from_env(env):
    """{side: read() -> (pad midpoint (3,), hand rotation (3, 3), jaw opening)} of the target arms with a jaw."""
    from scripts.g1d import scripted_demo as demo

    out = {}
    for robot in env.robot_manager.robot_list:
        if robot.type != "target" or getattr(robot, "ee_type", "gripper") != "gripper":
            continue
        arm = demo.Arm(env, robot)

        def read(arm=arm):
            pos, rot = arm.pose()
            return pos + rot.apply(arm.REACH), rot.as_matrix(), demo.jaw_opening(env, arm)

        out[robot.arm_name.split("_")[0]] = read
    return out


class Recorder:
    """Collects one episode's annotations: observe() on every recorded frame's observation, finish() at the end."""

    def __init__(self, env, labels, cameras, seed):
        self.labels, self.cameras = list(labels), list(cameras)
        self.lm = env.scene_manager.layout_manager
        self.origin = as_np(env.scene_manager.env_origins[0])[:3]
        self.hands = hands_from_env(env)
        self.objects = {}
        for label in self.labels:
            start = self.pose(label)
            tris = stage_triangles(env, label)
            if not len(tris):
                raise ValueError(f"--annotate: no rendered mesh under {label!r}")
            pts, nrm = sample_surface(tris, seed=seed)
            r0 = as_rot(start[3:])
            self.objects[label] = (pts - start[:3]) @ r0, nrm @ r0
        self.poses = {label: [] for label in self.labels}
        self.cams = {cam: dict(K=[], T_world_cam=[], extrinsic=[]) for cam in self.cameras}
        fields = ("bbox_visible", "bbox_amodal", "visible_ratio", "mask")
        self.rows = {(label, cam): {k: [] for k in fields} for label in self.labels for cam in self.cameras}
        self.hand_rows = {side: dict(grasp_point=[], rot=[], jaw=[]) for side in self.hands}

    def pose(self, label):
        return np.concatenate([as_np(v).reshape(-1) for v in self.lm.get_instance_pose(0, label=label)])

    def observe(self, obs):
        poses = {label: self.pose(label) for label in self.labels}
        for label, pose in poses.items():
            self.poses[label].append(pose)
        for cam in self.cameras:
            v = obs["vision"][cam]
            missing = [k for k in ("depth", "intrinsic_matrix", "extrinsic_matrix") if k not in v]
            if missing:
                raise KeyError(
                    f"{cam} observation has no {missing}: collect.py --annotate turns them on "
                    "(OFW_COLLECT_DEPTH, OFW_COLLECT_CAMERA_MATRICES)"
                )
            K = as_np(v["intrinsic_matrix"]).reshape(3, 3)
            observed = np.array(as_np(v["extrinsic_matrix"]), dtype=np.float64).reshape(4, 4)
            ext = as_np(v["extrinsic_matrix"]).reshape(4, 4).copy()
            ext[:3, 3] -= self.origin
            world_from_cam = ext @ USD_TO_CV
            depth = np.squeeze(as_np(v["depth"]))
            self.cams[cam]["K"].append(K)
            self.cams[cam]["T_world_cam"].append(world_from_cam)
            self.cams[cam]["extrinsic"].append(observed)
            for label, pose in poses.items():
                local, normals = self.objects[label]
                row = frame_boxes(K, world_from_cam, depth, to_world(pose, local), normals @ as_rot(pose[3:]).T)
                for key, value in row.items():
                    self.rows[label, cam][key].append(value)
        for side, read in self.hands.items():
            point, rot, jaw = read()
            self.hand_rows[side]["grasp_point"].append(np.asarray(point, dtype=float))
            self.hand_rows[side]["rot"].append(np.asarray(rot, dtype=float))
            self.hand_rows[side]["jaw"].append(float(jaw))

    def finish(self):
        """(datasets {path under annotations/: value}, summary for the quality sidecar)."""
        f32 = np.float32
        out = {"schema": SCHEMA}
        cams = {cam: {k: np.asarray(v) for k, v in c.items()} for cam, c in self.cams.items()}
        hands = {side: {k: np.asarray(v) for k, v in h.items()} for side, h in self.hand_rows.items()}
        for side, h in hands.items():
            out[f"hand/{side}/grasp_point"] = h["grasp_point"].astype(f32)
            out[f"hand/{side}/quat_wxyz"] = np.array([as_quat(r) for r in h["rot"]], dtype=f32).reshape(-1, 4)
            out[f"hand/{side}/jaw"] = h["jaw"].astype(f32)
        summary = dict(
            schema=SCHEMA,
            labels=self.labels,
            cameras=self.cameras,
            grasp={},
            first_visible_ratio={},
            point_visible_share={},
        )
        for label in self.labels:
            local, _ = self.objects[label]
            poses = np.asarray(self.poses[label])
            grasp = find_grasp(poses, hands, local)
            point = np.full(3, np.nan)
            if grasp["found"]:
                point = anchor(local, grasp["point_local"], grasp["approach_local"])
            out[f"{label}/pose"] = poses.astype(f32)
            out[f"{label}/surface_points_local"] = local.astype(f32)
            first = summary["first_visible_ratio"][label] = {}
            share = summary["point_visible_share"][label] = {}
            for cam in self.cameras:
                rows = {k: np.asarray(v) for k, v in self.rows[label, cam].items()}
                c = cams[cam]
                track, visible = point_track(poses, c["K"], c["T_world_cam"], rows.pop("mask"), local, point)
                for key, value in rows.items():
                    out[f"{label}/{cam}/{key}"] = value.astype(f32)
                out[f"{label}/{cam}/point"], out[f"{label}/{cam}/point_visible"] = track.astype(f32), visible
                first[cam] = round(float(rows["visible_ratio"][0]), 3)
                share[cam] = round(float(visible.mean()), 3)
            for key in ("found", "arm", "frame"):
                out[f"{label}/grasp/{key}"] = grasp[key]
            for key in ("point_local", "approach_local", "closing_local"):
                out[f"{label}/grasp/{key}"] = np.asarray(grasp[key], dtype=f32)
            out[f"{label}/grasp/anchor_local"] = point.astype(f32)
            out[f"{label}/grasp/jaw"] = f32(grasp["jaw"])
            summary["grasp"][label] = {k: grasp[k] for k in ("found", "arm", "frame")}
        return out, summary

    def camera_matrices(self):
        """{camera: {intrinsic_matrix (3, 3), extrinsic_matrices (T, 4, 4)}} for vision/<camera>/, as
        collect.DepthRecorder records them: the first frame's intrinsics, the extrinsics as observed (USD axes)."""
        return {
            cam: dict(
                intrinsic_matrix=np.asarray(c["K"][0], dtype=np.float64),
                extrinsic_matrices=np.asarray(c["extrinsic"], dtype=np.float64),
            )
            for cam, c in self.cams.items()
        }


def overlay(path, out, every=10):
    """Draw every `every`-th frame's annotations on its images (<out>/<camera>_<frame>.jpg): per label the visible
    box (green), the amodal box (yellow), its visible share, and the grasp point (red, hollow when hidden)."""
    import cv2
    import h5py

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with h5py.File(path, "r") as f:
        notes = f["annotations"]
        labels = [k for k, g in notes.items() if isinstance(g, h5py.Group) and "grasp" in g]  # not hand/
        for cam in f["vision"]:
            colors = f[f"vision/{cam}/colors"]
            for t in range(0, len(colors), every):
                img = cv2.imdecode(np.frombuffer(colors[t], np.uint8), cv2.IMREAD_COLOR)
                for label in labels:
                    g = notes[label][cam]
                    for key, colour, width in (("bbox_amodal", (0, 255, 255), 1), ("bbox_visible", (0, 255, 0), 2)):
                        b = g[key][t]
                        if np.isfinite(b).all():
                            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), colour, width)
                    b = g["bbox_amodal"][t]
                    if np.isfinite(b).all():
                        text = f"{label} vis {g['visible_ratio'][t]:.0%}"
                        cv2.putText(img, text, (int(b[0]), max(int(b[1]) - 4, 12)), 0, 0.45, (0, 255, 0), 1)
                    p = g["point"][t]
                    if np.isfinite(p).all():
                        cv2.circle(img, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1 if g["point_visible"][t] else 2)
                name = out / f"{cam}_{t:04d}.jpg"
                cv2.imwrite(str(name), img)
                written.append(name)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    draw = sub.add_parser("overlay", help="draw an episode's annotations on its images")
    draw.add_argument("episode", type=Path, help="episode_*.hdf5 recorded with --annotate")
    draw.add_argument("--out", type=Path, required=True)
    draw.add_argument("--every", type=int, default=10, help="every N-th frame")
    args = parser.parse_args()
    print(f"{len(overlay(args.episode, args.out, args.every))} images in {args.out}")


if __name__ == "__main__":
    main()
