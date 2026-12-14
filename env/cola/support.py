"""Support of the foam on the cola: vertical kinematic columns whose tops follow the local cola surface in the cup.

Footprints (cup frame): overlapping circles on a hex grid plus an edge ring of smaller circles along the inner wall;
their union covers the cross-section with openings far smaller than a foam particle (largest_opening vs pass_limit in
report()). The columns collide with the foam's particle system only: they filter a collision group holding everything
else (`others`, e.g. /World and the cola's particle system, minus the columns and the foam), so the cola, the cup, the
vessel and any object pass through them.

Local surface per column: the cup's cola particles binned into the columns' (Voronoi) cells, the stream and falling
drops left out; the height is the k-th highest particle of the cell (k = cell area x topk_depth / particle volume, a
fixed depth below the local top, robust against single drops) + topk_depth. Then light smoothing over the overlapping
neighbours, a rate limit and an exponential smoothing in time. The columns are moved through their USD translate ops.
"""

import math

import numpy as np
from scipy.spatial import cKDTree


def layout(r_in, pitch, hex_k, ring_r, ring_chord, clear):
    """Column footprints in the cup frame for inner radius r_in: centres (n, 2) and radii (n,)."""
    r_hex = hex_k * pitch / math.sqrt(3)
    R_ring = r_in - clear - ring_r
    n_ring = int(math.ceil(math.pi / math.asin(min(ring_chord * ring_r / (2 * R_ring), 1.0))))
    ph = np.arange(n_ring) * 2 * math.pi / n_ring
    ring = np.column_stack([R_ring * np.cos(ph), R_ring * np.sin(ph)])
    m = int(math.ceil(r_in / pitch)) + 2
    i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1), indexing="ij")
    hx = np.column_stack([(i + 0.5 * j).ravel() * pitch, (j * math.sqrt(3) / 2).ravel() * pitch])
    hx = hx[np.hypot(hx[:, 0], hx[:, 1]) + r_hex <= r_in - clear + 1e-12]
    return np.vstack([hx, ring]), np.r_[np.full(len(hx), r_hex), np.full(n_ring, ring_r)]


def largest_opening(c, r, r_in, res=0.0001):
    """Diameter of the largest disk inside the cup that no footprint covers (m)."""
    from scipy.ndimage import distance_transform_edt

    n = int(math.ceil(2 * r_in / res)) + 3
    ax = (np.arange(n) - n / 2 + 0.5) * res
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    free = X * X + Y * Y < r_in * r_in
    for (cx, cy), rr in zip(c, r):
        free &= (X - cx) ** 2 + (Y - cy) ** 2 > rr * rr
    return 2 * float(distance_transform_edt(free).max()) * res


def topk_height(cell, z, ncell, k, z_lo, z_hi, hb=0.0005):
    """Per cell the height of the k-th highest particle (k per cell, may be fractional), from a z histogram; NaN where
    a cell holds fewer than k particles."""
    nb = int(math.ceil((z_hi - z_lo) / hb))
    b = np.clip(((z - z_lo) / hb).astype(np.int64), 0, nb - 1)
    H = np.bincount(cell * nb + b, minlength=ncell * nb).reshape(ncell, nb)
    C = np.cumsum(H[:, ::-1], axis=1)  # particles at or above each bin, from the top
    kk = np.broadcast_to(np.asarray(k, float), (ncell,))
    j = np.argmax(C >= kk[:, None], axis=1)  # first bin from the top where the count reaches k
    prev = np.where(j > 0, C[np.arange(ncell), np.maximum(j - 1, 0)], 0)
    inbin = H[np.arange(ncell), nb - 1 - j]
    frac = np.where(inbin > 0, (kk - prev) / np.maximum(inbin, 1), 0.5)
    return np.where(C[:, -1] >= kk, z_lo + (nb - j - frac) * hb, np.nan)


class Columns:
    def __init__(self, stage, cfg, cup, foam_system, foam_set, rest_offset, particle_volume, others, root):
        """cfg: the recipe's `support` block; cup: dict(center, r_in, z_bottom, z_rim) in world (upright cup);
        rest_offset: the foam system's particle-rigid rest offset; particle_volume: cola volume per particle."""
        from pxr import Gf, UsdGeom, UsdPhysics

        self.cfg, self.root = cfg, root
        self.c0 = np.asarray(cup["center"], float)
        self.r_in, self.z_bot, self.rim = cup["r_in"], cup["z_bottom"], cup["z_rim"]
        self.vp, self.L = particle_volume, cfg["length"]
        self.cl, self.rl = layout(self.r_in, cfg["pitch"], cfg["hex_k"], cfg["ring_r"], cfg["ring_chord"], cfg["clear"])
        self.n = len(self.cl)
        self.opening = largest_opening(self.cl, self.rl, self.r_in)
        self.pass_limit = 2 * rest_offset  # a foam particle passes an opening only if its centre stays rest_offset off
        self.top = np.full(self.n, self.z_bot + cfg["gap"])
        UsdGeom.Xform.Define(stage, root)
        self.ops = []
        for i, ((x, y), r) in enumerate(zip(self.cl, self.rl)):
            cyl = UsdGeom.Cylinder.Define(stage, f"{root}/c_{i:03d}")
            cyl.CreateRadiusAttr(float(r))
            cyl.CreateHeightAttr(float(self.L))
            cyl.CreateAxisAttr("Z")
            op = cyl.AddTranslateOp()
            op.Set(Gf.Vec3d(float(self.c0[0] + x), float(self.c0[1] + y), float(self.top[i] - self.L / 2)))
            self.ops.append(op)
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(cyl.GetPrim()).CreateKinematicEnabledAttr(True)
            UsdGeom.Imageable(cyl.GetPrim()).MakeInvisible()
        # an inverted filter would not reach colliders that are in no group (the cola's particle system): name them
        g = UsdPhysics.CollisionGroup.Define(stage, f"{root}/cg_columns")
        g.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(root)
        go = UsdPhysics.CollisionGroup.Define(stage, f"{root}/cg_others")
        col = go.GetCollidersCollectionAPI()
        for p in others:
            col.CreateIncludesRel().AddTarget(p)
        for p in (root, foam_system, foam_set):
            col.CreateExcludesRel().AddTarget(p)
        g.CreateFilteredGroupsRel().AddTarget(go.GetPath())
        # cells: nearest column centre (Voronoi) on a 1 mm raster of the cup frame; covering columns per raster point
        self.res = 0.001
        self.m = int(math.ceil(self.r_in / self.res)) + 2
        ax = (np.arange(2 * self.m + 1) - self.m) * self.res
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        R = np.column_stack([X.ravel(), Y.ravel()])
        _, near = cKDTree(self.cl).query(R)
        self.cell_of = near.reshape(X.shape).astype(np.int32)
        inside = (X * X + Y * Y < self.r_in**2).ravel()
        self.area = np.bincount(near[inside], minlength=self.n) * self.res**2
        cover = np.full((len(R), 6), -1, np.int32)
        for i, ((x, y), r) in enumerate(zip(self.cl, self.rl)):
            for h in np.where((R[:, 0] - x) ** 2 + (R[:, 1] - y) ** 2 <= r * r)[0]:
                s = np.where(cover[h] < 0)[0]
                if len(s):
                    cover[h, s[0]] = i
        self.cover = cover.reshape(X.shape + (cover.shape[1],))
        d = np.hypot(*(self.cl[:, None, :] - self.cl[None, :, :]).transpose(2, 0, 1))
        self.adj = (d < (self.rl[:, None] + self.rl[None, :]) * 1.05) & (d > 0)
        self.W = self.adj / np.maximum(self.adj.sum(1, keepdims=True), 1)
        self.t_last = None

    def report(self):
        return {
            "columns": self.n,
            "hex_radius_mm": round(float(self.rl.max()) * 1e3, 2),
            "ring_radius_mm": round(float(self.rl.min()) * 1e3, 2),
            "largest_opening_mm": round(self.opening * 1e3, 3),
            "foam_pass_limit_mm": round(self.pass_limit * 1e3, 3),
        }

    def _raster(self, xy, cup_xy):
        q = np.asarray(xy, float).reshape(-1, 2) - cup_xy
        i = np.clip(np.rint(q / self.res).astype(int) + self.m, 0, 2 * self.m)
        return i[:, 0], i[:, 1]

    def support_at(self, xy, cup_xy):
        """Support height under each world xy: the top of the highest column covering it."""
        ix, iy = self._raster(xy, cup_xy)
        cv = self.cover[ix, iy]
        tops = np.where(cv >= 0, self.top[np.maximum(cv, 0)], -np.inf).max(1)
        return np.where(np.isfinite(tops), tops, self.top[self.cell_of[ix, iy]])

    def update(self, t, P, Uz, cup_xy, level_vol):
        """P: the cup's cola particles (n, 3), Uz their vertical speeds (m/s), level_vol: the cup's volume level."""
        cfg = self.cfg
        dt = 0.0 if self.t_last is None else t - self.t_last
        self.t_last = t
        Q = P[~((Uz < -cfg["fall_vz"]) & (P[:, 2] > level_vol - 0.002))]  # without the stream and falling drops
        ix, iy = self._raster(Q[:, :2], cup_xy)
        k = np.maximum(self.area * cfg["topk_depth"] / self.vp, 3.0)
        h = topk_height(self.cell_of[ix, iy], Q[:, 2], self.n, k, self.z_bot - 0.001, self.rim + 0.04)
        h = np.where(np.isfinite(h), h + cfg["topk_depth"], self.z_bot)
        hs = (1 - cfg["smooth"]) * h + cfg["smooth"] * (self.W @ h)
        target = np.clip(hs + cfg["gap"], self.z_bot + cfg["gap"], self.rim + 0.01)
        for _ in range(3):  # neighbours never differ by more than the column length (minus a margin)
            target = np.maximum(target, np.where(self.adj, target[None, :], -np.inf).max(1) - (self.L - 0.004))
        if dt > 0:
            step = cfg["vmax"] * dt
            self.top = np.clip(self.top + cfg["alpha"] * (target - self.top), self.top - step, self.top + step)
        else:
            self.top = target
        self._write(cup_xy)

    def _write(self, cup_xy):
        from pxr import Gf, Sdf

        W = np.column_stack([cup_xy + self.cl, self.top - self.L / 2])
        with Sdf.ChangeBlock():
            for op, w in zip(self.ops, W):
                op.Set(Gf.Vec3d(*map(float, w)))
