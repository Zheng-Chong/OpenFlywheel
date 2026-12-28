"""Idealized grasp of a particle-cloth garment by the parallel grippers (Dex1-1) of the target robots.

PhysX particle cloth collides only at its nodes (about 1 cm apart, a few mm contact shell), so fingertips closing on a
flat cloth catch it by a hair or not at all. Here a closing gripper takes hold of the cloth instead: once its
openness (0 closed .. 1 open, measured on the finger joints) falls below CLOSE, the nodes lying in the space between
its two pads are attached to the hand; every physics step they are put back at their place in the hand frame and given
the hand's velocity. They are let go when the openness rises above OPEN. Collisions, the cloth's own dynamics and
everything else stay physical; only the hold is idealized (as cloth benchmarks such as SoftGym and GarmentLab do).

The task calls update() before each physics step (TaskEnv.sim_step) and reset() with the episode. Where no PhysX
tensor view can be made (Isaac Sim 5.1: any GPU but physical 0) the nodes go through GarmentObject's USD points,
which follow the physics only when synced: update() writes them only after they have changed since its last write.
"""

import torch

CLOSE, OPEN = 0.2, 0.4  # gripper openness: take hold below CLOSE, let go above OPEN
# The space between the pads in the hand (dex1_base_link) frame, m: along the fingers (x) from the pads' start to just
# past the fingertips, across the jaw (y) between the two fingertip links (their origins are the pads' inner faces)
# and this much beyond (the cloth's contact shell), along the fingers' width (z) within the pads' half width
# (meshes/dex1_1/Link{1,2}_3.STL: pads 0.097 .. 0.145 m out, 28.4 mm wide)
PAD_X = (0.090, 0.155)  # 10 mm past the tips: the nodes under fingertips just over the cloth
PAD_Y_EXTRA = 0.002
PAD_Z = 0.0145
# where held nodes are kept, along the fingers: 5 mm past the tips (the pads' faces would push them, and the closed
# fingers, nodes inside them, jammed on them)
HOLD_X = 0.150


def _quat_apply(q, v):
    """Rotate vectors v (..., 3) by wxyz quaternions q (..., 4)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _quat_apply_inverse(q, v):
    return _quat_apply(torch.cat([q[..., :1], -q[..., 1:]], dim=-1), v)


class GarmentGrasp:
    def __init__(self, env, label):
        self.env, self.label = env, label
        rm = env.robot_manager
        self.hands = []
        for robot in rm.robot_list:
            if robot.type != "target":
                continue
            key = rm.robot_key[rm.robot_list.index(robot)]
            side = robot.ee_link_name.split("_dex1")[0]  # left / right
            tips = [key.body_names.index(f"{side}_dex1_finger_link_{i}_tip") for i in (1, 2)]
            lo, hi = robot.gripper_scale
            self.hands.append(
                dict(
                    key=key,
                    base=key.body_names.index(robot.ee_link_name),
                    tips=tips,
                    fingers=list(robot.gripper_joint_indices),
                    scale=(lo, hi, robot.gripper_move["sign"]),
                )
            )
        self.reset()

    def reset(self):
        self.held = [[None for _ in self.hands] for _ in range(self.env.num_envs)]  # (node ids, offsets in hand)
        self.views = {}  # mesh prim path: PhysX particle-cloth tensor view (the scene reload makes new prims)
        self.written = [None] * self.env.num_envs  # USD mode: the points last written

    def view(self, env_idx):
        """The PhysX tensor view of env `env_idx`'s garment, or None where Isaac Sim 5.1 cannot make one (any GPU but
        physical 0): then the USD points of GarmentObject's ClothPrim, whose reads fall back to them."""
        lm = self.env.scene_manager.layout_manager
        garment = lm.get_scene_object(env_idx, lm.get_instance_name(env_idx, self.label))
        path = garment.mesh_prim_path
        if path not in self.views:
            from isaacsim.core.simulation_manager import SimulationManager

            view = SimulationManager.get_physics_sim_view().create_particle_cloth_view(path)
            if view is not None and getattr(view, "_backend", None) is None:  # made, but empty
                view = None
            if view is not None and view.count != 1:
                raise RuntimeError(f"{path}: {view.count} particle cloths in the view")
            self.views[path] = view
        return self.views[path], garment

    def nodes(self, env_idx):
        """Env `env_idx`'s garment nodes (n, 3), world frame, as a torch tensor."""
        view, garment = self.view(env_idx)
        if view is None:
            return torch.as_tensor(garment.sample_mesh_vertices()[0], dtype=torch.float32)
        return view.get_positions().reshape(-1, 3)

    @staticmethod
    def _write_usd(garment, world):
        """Set the USD points (the prim's local frame) of `garment` from world positions `world` (n, 3)."""
        import numpy as np
        from pxr import Vt

        pos, quat = (np.asarray(v.cpu() if hasattr(v, "cpu") else v, dtype=float) for v in garment.get_world_pose())
        scale = np.asarray(garment.get_world_scale().cpu() if hasattr(garment.get_world_scale(), "cpu") else
                           garment.get_world_scale(), dtype=float)  # fmt: skip
        w, x, y, z = quat
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip
        local = (np.asarray(world, dtype=float) - pos) @ rot / scale
        garment.prim.GetAttribute("points").Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))

    def _openness(self, hand):
        q = hand["key"].data.joint_pos[:, hand["fingers"]].mean(dim=-1)
        lo, hi, sign = hand["scale"]
        return (q - lo) / (hi - lo) if sign == 1 else (hi - q) / (hi - lo)

    def update(self):
        openness = [self._openness(h) for h in self.hands]
        for env_idx in range(self.env.num_envs):
            want = [
                self.held[env_idx][k] is not None or float(openness[k][env_idx]) < CLOSE for k in range(len(self.hands))
            ]
            if not any(want):
                continue
            view, garment = self.view(env_idx)
            usd = view is None
            device = self.hands[0]["key"].data.joint_pos.device
            flat = self.nodes(env_idx).to(device) if usd else view.get_positions()
            if usd and self.written[env_idx] is not None and torch.equal(flat, self.written[env_idx]):
                continue  # the USD points still hold what was written: not synced with the physics since
            nodes = flat.reshape(1, -1, 3)  # world
            velocities = None
            changed = False
            for k, hand in enumerate(self.hands):
                if not want[k]:
                    continue
                data = hand["key"].data
                pose = data.body_link_pose_w[env_idx, hand["base"]]
                pos, quat = pose[:3], pose[3:7]
                held = self.held[env_idx][k]
                if held is not None and float(openness[k][env_idx]) > OPEN:
                    self.held[env_idx][k] = None
                    continue
                if held is None:
                    local = _quat_apply_inverse(quat.expand(nodes.shape[1], 4), nodes[0] - pos)
                    tips = _quat_apply_inverse(
                        quat.expand(2, 4), data.body_link_pose_w[env_idx, hand["tips"], :3] - pos
                    )
                    y_lo, y_hi = tips[:, 1].min() - PAD_Y_EXTRA, tips[:, 1].max() + PAD_Y_EXTRA
                    inside = (
                        (local[:, 0] > PAD_X[0])
                        & (local[:, 0] < PAD_X[1])
                        & (local[:, 1] > y_lo)
                        & (local[:, 1] < y_hi)
                        & (local[:, 2].abs() < PAD_Z)
                    )
                    ids = torch.nonzero(inside).flatten()
                    if len(ids) == 0:
                        continue
                    # where they are, those between the pads moved out along the fingers to just past the tips (clear
                    # of the pads). Gathered onto one point, nodes 1 cm apart jerked the whole towel 2-4 cm.
                    hold = local[ids].clone()
                    hold[:, 0] = hold[:, 0].clamp(min=HOLD_X)
                    held = self.held[env_idx][k] = (ids, hold)
                ids, offsets = held
                nodes[0, ids] = pos + _quat_apply(quat.expand(len(ids), 4), offsets)
                if not usd:
                    if velocities is None:
                        velocities = view.get_velocities()
                    velocities.reshape(1, -1, 3)[0, ids] = data.body_lin_vel_w[env_idx, hand["base"]]
                changed = True
            if changed and usd:
                self._write_usd(garment, nodes[0].cpu().numpy())
                self.written[env_idx] = self.nodes(env_idx).to(device)
            elif changed:
                index = torch.arange(1, dtype=torch.int32, device=flat.device)
                view.set_positions(flat, index)
                view.set_velocities(velocities, index)

    def held_nodes(self, env_idx):
        """Per hand: the ids of the nodes it holds in env `env_idx` (empty when none)."""
        return [[] if h is None else h[0].tolist() for h in self.held[env_idx]]
