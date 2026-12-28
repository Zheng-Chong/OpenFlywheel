"""CPU-only URDF forward kinematics for model audits and geometry previews."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

try:
    from src import ofw_native as _ofw_native
except Exception:  # pragma: no cover - optional native extension
    _ofw_native = None


def vector(text, default=(0, 0, 0)):
    return np.array([float(x) for x in text.split()]) if text else np.array(default, dtype=float)


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def origin_transform(element):
    result = np.eye(4)
    if element is None:
        return result
    roll, pitch, yaw = vector(element.get("rpy"))
    result[:3, :3] = rotation((0, 0, 1), yaw) @ rotation((0, 1, 0), pitch) @ rotation((1, 0, 0), roll)
    result[:3, 3] = vector(element.get("xyz"))
    return result


class CompiledURDF:
    """Topologically sorted, mimic-folded URDF kinematic tree with zero-GIL C++17 batch FK."""

    def __init__(self, root):
        joints = {j.get("name"): j for j in root.findall("joint")}
        children_by_parent = {}
        child_links = set()
        for joint in joints.values():
            parent_link = joint.find("parent").get("link")
            child_link = joint.find("child").get("link")
            if child_link in child_links:
                raise ValueError("URDF has multiple parents or a cycle")
            child_links.add(child_link)
            children_by_parent.setdefault(parent_link, []).append(joint)

        all_links = {link.get("name") for link in root.findall("link")}
        roots = all_links - child_links
        if len(roots) != 1:
            raise ValueError("URDF must have a single root")
        root_link = roots.pop()

        # Resolve affine mimic chains: q(j) = mul * q(base_joint) + offset
        resolved_mimic = {}

        def resolve_mimic(name, active=()):
            if name in active:
                raise ValueError("Mimic cycle")
            if name in resolved_mimic:
                return resolved_mimic[name]
            mimic = joints[name].find("mimic")
            if mimic is None:
                res = (name, 1.0, 0.0)
            else:
                base, mul0, off0 = resolve_mimic(mimic.get("joint"), (*active, name))
                mul = float(mimic.get("multiplier", "1"))
                off = float(mimic.get("offset", "0"))
                res = (base, mul0 * mul, off0 * mul + off)
            resolved_mimic[name] = res
            return res

        # BFS topological sort starting at root_link
        link_names = [root_link]
        link_index = {root_link: 0}
        parents = [-1]
        origins = [np.eye(4, dtype=np.float64)]
        axes = [np.array([1.0, 0.0, 0.0], dtype=np.float64)]
        joint_types = [0]
        q_src_names = [None]
        q_mul = [0.0]
        q_off = [0.0]

        queue = [root_link]
        visited_joints = 0
        q_name_to_idx = {}
        active_joint_names = []

        while queue:
            cur_link = queue.pop(0)
            p_idx = link_index[cur_link]
            for joint in children_by_parent.get(cur_link, ()):
                child_link = joint.find("child").get("link")
                if child_link in link_index:
                    raise ValueError("URDF has multiple parents or a cycle")
                visited_joints += 1
                kind = joint.get("type")
                jname = joint.get("name")
                if kind == "fixed":
                    jt = 0
                    ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    base_name, mul, off = None, 0.0, 0.0
                elif kind in ("revolute", "continuous", "prismatic"):
                    jt = 1 if kind in ("revolute", "continuous") else 2
                    ax_el = joint.find("axis")
                    ax = vector(ax_el.get("xyz") if ax_el is not None else None, (1, 0, 0))
                    if jt == 1:
                        ax_n = float(np.linalg.norm(ax))
                        if ax_n > 0.0:
                            ax = ax / ax_n
                    base_name, mul, off = resolve_mimic(jname)
                    if base_name not in q_name_to_idx:
                        q_name_to_idx[base_name] = len(active_joint_names)
                        active_joint_names.append(base_name)
                else:
                    raise ValueError(f"Unsupported joint type: {kind}")

                link_index[child_link] = len(link_names)
                link_names.append(child_link)
                parents.append(p_idx)
                origins.append(origin_transform(joint.find("origin")))
                axes.append(ax)
                joint_types.append(jt)
                q_src_names.append(base_name)
                q_mul.append(mul)
                q_off.append(off)
                queue.append(child_link)

        if visited_joints != len(joints):
            raise ValueError("URDF has a disconnected joint tree")

        self.link_names = tuple(link_names)
        self.link_index = link_index
        self.active_joint_names = tuple(active_joint_names)
        self.joint_to_idx = q_name_to_idx
        self.num_links = len(link_names)
        self.num_active = len(active_joint_names)

        self.parents = np.asarray(parents, dtype=np.int32)
        self.origins = np.ascontiguousarray(origins, dtype=np.float64)
        self.axes = np.ascontiguousarray(axes, dtype=np.float64)
        self.joint_types = np.asarray(joint_types, dtype=np.int32)
        self.q_src = np.asarray([-1 if n is None else q_name_to_idx[n] for n in q_src_names], dtype=np.int32)
        self.q_mul = np.asarray(q_mul, dtype=np.float64)
        self.q_off = np.asarray(q_off, dtype=np.float64)

    def pack_q(self, supplied=None):
        q = np.zeros(self.num_active, dtype=np.float64)
        if supplied:
            j2i = self.joint_to_idx
            for name, val in supplied.items():
                idx = j2i.get(name)
                if idx is not None:
                    q[idx] = float(val)
        return q

    def fk_batch(self, q_batch, t_root=None):
        """Evaluate FK for a batch of joint arrays ``q_batch`` of shape ``(B, num_active)`` -> ``(B, L, 4, 4)``."""
        qb = np.ascontiguousarray(q_batch, dtype=np.float64)
        if qb.ndim == 1:
            qb = qb[None, :]
        if _ofw_native is not None and _ofw_native.HAS_NATIVE_KIN_GEOM:
            return _ofw_native.urdf_fk_batch(
                self.parents,
                self.origins,
                self.axes,
                self.joint_types,
                self.q_src,
                self.q_mul,
                self.q_off,
                qb,
                t_root,
            )

        # Pure-NumPy precompiled fallback
        B = qb.shape[0]
        L = self.num_links
        out = np.empty((B, L, 4, 4), dtype=np.float64)
        if t_root is None:
            out[:, 0] = np.eye(4, dtype=np.float64)
        else:
            tr = np.asarray(t_root, dtype=np.float64)
            out[:, 0] = tr if tr.ndim == 3 else tr[None, :, :]
        for b in range(B):
            q = qb[b]
            tf = out[b]
            for i in range(1, L):
                t = tf[self.parents[i]] @ self.origins[i]
                jt = self.joint_types[i]
                if jt != 0:
                    src = self.q_src[i]
                    angle = (q[src] * self.q_mul[i] if src >= 0 else 0.0) + self.q_off[i]
                    motion = np.eye(4, dtype=np.float64)
                    if jt == 1:
                        motion[:3, :3] = rotation(self.axes[i], angle)
                    else:
                        motion[:3, 3] = self.axes[i] * angle
                    t = t @ motion
                tf[i] = t
        return out

    def fk(self, supplied=None, t_root=None):
        """Return ``{link_name: 4x4 transform}``."""
        q = self.pack_q(supplied)[None, :]
        mats = self.fk_batch(q, t_root=t_root)[0]
        return {name: mats[i] for i, name in enumerate(self.link_names)}


def compile_urdf(root):
    """Compile an ElementTree URDF root into a reusable ``CompiledURDF``."""
    return CompiledURDF(root)


def fk(root, supplied=None):
    return CompiledURDF(root).fk(supplied)


def visuals(path, q=None, simplify_faces=None, measured_mimics=False):
    import trimesh

    path = Path(path)
    root = ET.parse(path).getroot()
    if measured_mimics and q is not None:
        for joint in root.findall("joint"):
            mimic = joint.find("mimic")
            if mimic is not None and joint.get("name") in q:
                joint.remove(mimic)
    transforms = fk(root, q)
    result = []
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            geometry = visual.find("geometry/mesh")
            if geometry is None:
                raise ValueError("This model audit expects mesh geometry")
            mesh = trimesh.load(path.parent / geometry.get("filename"), force="mesh", process=False)
            if simplify_faces and len(mesh.faces) > simplify_faces:
                # STL repeats each triangle's vertices. Weld those duplicates
                # before preview decimation so whole disconnected facets are
                # not discarded. The frozen source STL remains untouched.
                mesh.merge_vertices()
                mesh = mesh.simplify_quadric_decimation(face_count=simplify_faces)
            mesh.apply_scale(vector(geometry.get("scale"), (1, 1, 1)))
            mesh.apply_transform(transforms[link.get("name")] @ origin_transform(visual.find("origin")))
            color = visual.find("material/color")
            rgba = (
                vector(color.get("rgba"), (0.65, 0.65, 0.68, 1))
                if color is not None
                else np.array([0.65, 0.65, 0.68, 1])
            )
            mesh.visual.face_colors = np.tile(np.rint(rgba * 255).astype(np.uint8), (len(mesh.faces), 1))
            result.append((link.get("name"), mesh, rgba))
    return result
