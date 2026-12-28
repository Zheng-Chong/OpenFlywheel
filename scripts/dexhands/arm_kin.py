"""G1-D arm kinematics from robot.urdf, without the simulator: forward kinematics of one arm from the torso link and a
converged, joint-limit-aware IK. scripted_demo.Arm.ik takes one damped least-squares step from the measured joints
per action; next to a joint limit or a singularity that step keeps chasing and the arm swung 0.4 m off its target
(e.g. cup-grasping tasks). Here each target is solved to
convergence from a seed (the current joints) and the solution nearest the seed is kept.

    python scripts/dexhands/arm_kin.py   # self-test: FK / IK round trip on random reachable poses
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "real2sim/robot/g1d_wuji_hand2_2/robot.urdf"


def _tf(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    t[:3, 3] = xyz
    return t


class Chain:
    """Joints from `base` to `tip` (robot.urdf): fixed origins and revolute / prismatic axes."""

    def __init__(self, tip, base="torso_link", urdf=URDF, *, human_profile=None):
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
        chain, link = [], tip
        while link != base:
            j = joints[link]
            chain.append(j)
            link = j.find("parent").get("link")
        self.steps = []  # (origin 4x4, axis or None, prismatic)
        self.names, lim = [], []
        for j in reversed(chain):
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()] if o is not None else [0.0] * 3
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0.0] * 3
            moving = j.get("type") in ("revolute", "prismatic", "continuous")
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()]) if moving else None
            self.steps.append((_tf(xyz, rpy), axis, j.get("type") == "prismatic"))
            if moving:
                self.names.append(j.get("name"))
                lt = j.find("limit")
                lim.append((float(lt.get("lower")), float(lt.get("upper"))))
        self.hw_limits = np.array(lim, dtype=np.float64)
        self._human_profile = human_profile
        from scripts.dexhands import human_limits as _hl

        self.limits = _hl.apply_human_limits_by_name(self.names, self.hw_limits, profile=human_profile)

    def frames(self, q):
        """Each moving joint's (position, world axis) and the tip's 4x4, in the base frame."""
        t, out, k = np.eye(4), [], 0
        for origin, axis, prismatic in self.steps:
            t = t @ origin
            if axis is not None:
                out.append((t[:3, 3].copy(), t[:3, :3] @ axis, prismatic))
                m = np.eye(4)
                if prismatic:
                    m[:3, 3] = axis * q[k]
                else:
                    m[:3, :3] = Rotation.from_rotvec(axis * q[k]).as_matrix()
                t = t @ m
                k += 1
        return out, t

    def fk(self, q, reach=np.zeros(3)):
        """The point `reach` (tip frame) and the tip's rotation, in the base frame."""
        _, t = self.frames(q)
        return t[:3, 3] + t[:3, :3] @ reach, Rotation.from_matrix(t[:3, :3])

    def jacobian(self, q, reach=np.zeros(3)):
        joints, t = self.frames(q)
        p = t[:3, 3] + t[:3, :3] @ reach
        jac = np.zeros((6, len(q)))
        for i, (o, a, prismatic) in enumerate(joints):
            jac[:3, i] = a if prismatic else np.cross(a, p - o)
            jac[3:, i] = 0.0 if prismatic else a
        return jac, p, Rotation.from_matrix(t[:3, :3])

    def ik(self, point, rot, seed, reach=np.zeros(3), w_rot=0.3, margin=0.05, iters=200, tol=(0.002, 1.0)):
        """Joints putting `reach` at `point` with the tip at `rot` (base frame), from `seed`: (q, m off, deg off)."""
        from scripts.dexhands import human_limits as _hl

        eff_lim = _hl.apply_human_limits_by_name(self.names, self.hw_limits, margin=margin, profile=self._human_profile)
        lo, hi = eff_lim[:, 0], eff_lim[:, 1]
        q = np.clip(np.asarray(seed, float), lo, hi)
        lam = 0.01
        for _ in range(iters):
            jac, p, r = self.jacobian(q, reach)
            err = np.r_[point - p, w_rot * (rot * r.inv()).as_rotvec()]
            e_pos, e_deg = np.linalg.norm(err[:3]), np.degrees(np.linalg.norm(err[3:]) / w_rot)
            if e_pos < tol[0] and e_deg < tol[1]:
                break
            jac[3:] *= w_rot
            free = np.ones(len(q), bool)
            for _ in range(2):  # joints at a limit and pushed past it are dropped from the step
                jf = jac * free
                dq = jf.T @ np.linalg.solve(jf @ jf.T + lam**2 * np.eye(6), err)
                stuck = ((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0))
                if not np.any(stuck & free):
                    break
                free &= ~stuck
            step = np.max(np.abs(dq))
            q = np.clip(q + dq * min(1.0, 0.3 / max(step, 1e-9)), lo, hi)
        side = _hl.infer_arm_side(joint_names=self.names)
        if side is not None and len(q) == 7:
            q = _hl.project_arm_clear_of_torso(q, side, eff_lim, profile=self._human_profile)
        p, r = self.fk(q, reach)
        return q, float(np.linalg.norm(point - p)), float(np.degrees((rot * r.inv()).magnitude()))

    def solve(self, point, rot, seed, reach=np.zeros(3), seeds=12, rng=None, **kw):
        """ik from `seed`, and when that misses, from perturbed seeds: the reaching solution nearest `seed`."""
        best = self.ik(point, rot, seed, reach, **kw)
        if best[1] < 0.005 and best[2] < 3.0:
            return best
        rng = rng or np.random.default_rng(0)
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        for _ in range(seeds):
            s = np.clip(np.asarray(seed) + rng.normal(0.0, 0.6, len(seed)), lo, hi)
            cand = self.ik(point, rot, s, reach, **kw)
            ok_c, ok_b = cand[1] < 0.005 and cand[2] < 3.0, best[1] < 0.005 and best[2] < 3.0
            if ok_c and (not ok_b or np.linalg.norm(cand[0] - seed) < np.linalg.norm(best[0] - seed)):
                best = cand
            elif not ok_b and cand[1] + 0.002 * cand[2] < best[1] + 0.002 * best[2]:
                best = cand
        return best

    def margins(self, q):
        """Each joint's distance (rad) to its nearer limit."""
        return np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for side in ("l", "r"):
        ch = Chain(f"{side}_mount")
        worst = 0.0
        for _ in range(50):
            q0 = rng.uniform(ch.limits[:, 0] * 0.7, ch.limits[:, 1] * 0.7)
            p, r = ch.fk(q0, np.array([0.0, -0.05, -0.1]))
            q, e, d = ch.solve(p, r, q0 + rng.normal(0, 0.2, 7), np.array([0.0, -0.05, -0.1]))
            worst = max(worst, e)
        print(side, ch.names, "worst IK miss", round(worst, 4))
