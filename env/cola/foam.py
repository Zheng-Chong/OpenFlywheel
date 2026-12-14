"""Foam on poured cola, on top of a platform FluidObject (the platform loaders are unchanged).

PhysX computes the foam's motion: a second, coarse PBD particle system (3 mm, a very viscous cohesive fluid, adhesion
0) that does not interact with the cola's system. What this code supplies is what PhysX has no model for:
- source (env.cola.source): CO2 released by the cola arriving in the cup, from the literature; it becomes foam
  particles born at PhysX diffuse particles inside the cup's cola (without any: around the stream's landing point,
  2-15 mm deep), each appearing after depth / bubble rise speed at the bottom of its local foam column (the column
  moves up), taken from a reserve of foam particles in a closed tank outside the scene;
- support (env.cola.support): kinematic columns under the foam that follow the local cola surface and collide with
  the foam only, so the foam floats on the cola that it does not otherwise see;
- liquid: forming foam takes its liquid (phi_liquid x foam volume) from the cup: those cola particles (the top layer
  under the birth points, never the stream) leave the cola set. Each foam particle drains its liquid towards the dry
  floor phi_dry (e-folding tau, while it rests on something); a bursting particle releases what is left. The drained
  liquid collects per column cell (in the cup / outside) and comes back as groups of new cola particles at the bottom
  of the foam (on the local cola surface in the cup, on the table outside). The cola set is resized at runtime
  (ParticleSet), so the liquid is conserved (report: cons_err_max_ml);
- decay: foam volume e-folding tau, taken from the exposed tops of the foam columns;
- look: the foam system's own PhysX isosurface, opaque white, double sided, 1 mm clear of the glass; PhysX diffuse
  particles inside the cup's cola drawn as faint bubbles.
Every amount comes from the asset's `physics.cola` recipe (env.cola.recipe, with the literature sources).

    foam = ColaFoam(stage, fluid, cup, recipe(inst_config), material_path=...)   # before the simulation is reset
    every recipe["foam"]["update_every"] physics steps, with the cola's world positions P (PhysX -> USD writeback on):
        foam.update(t, P, probe=(exit point, exit velocity, flow rate)); if foam.resize: keep, added = foam.resize
        foam.update_visuals()   # on rendered steps
"""

import math

import numpy as np
from scipy.spatial import cKDTree

from env.cola.source import CO2Source
from env.cola.support import Columns

RES_X = 1.0  # foam particles at x > 1 m are the reserve, in a tank outside the scene
TANK = {"c": (2.0, 0.0), "inner": (0.11, 0.11, 0.16), "floor": 0.05}
GROUP_SP = 0.0011  # spacing of the drained-liquid groups (the cola's rest spacing, 2 fluid rest offsets)


def _hex_disc(n_max=400):
    """Offsets of a planar hex lattice (spacing GROUP_SP), nearest to the origin first."""
    k = int(math.ceil(math.sqrt(n_max))) + 2
    i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij")
    xy = np.column_stack([(i + 0.5 * j).ravel(), (j * math.sqrt(3) / 2).ravel()]) * GROUP_SP
    return xy[np.argsort(np.hypot(xy[:, 0], xy[:, 1]), kind="stable")][:n_max]


HEX = _hex_disc()


def _vec3f(P):
    from pxr import Vt

    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(P, np.float32))


def ranks(key, z, rng):
    """Rank from the top (0 = highest) of each particle within its key group; ties at random."""
    o = np.lexsort((rng.random(len(z)), -z, key))
    k = key[o]
    first = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    rk = np.empty(len(z), int)
    rk[o] = np.arange(len(k)) - np.repeat(first, np.diff(np.r_[first, len(k)]))
    return rk


def _box(stage, path, center, size):
    from pxr import Gf, UsdGeom, UsdPhysics

    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdGeom.Imageable(c.GetPrim()).MakeInvisible()


def _closed_box(stage, path, center, inner, w=0.004):
    (cx, cy, cz), (ix, iy, iz) = center, inner
    _box(stage, path + "_bot", (cx, cy, cz - iz / 2 - w / 2), (ix + 2 * w, iy + 2 * w, w))
    _box(stage, path + "_top", (cx, cy, cz + iz / 2 + w / 2), (ix + 2 * w, iy + 2 * w, w))
    _box(stage, path + "_xm", (cx - ix / 2 - w / 2, cy, cz), (w, iy, iz))
    _box(stage, path + "_xp", (cx + ix / 2 + w / 2, cy, cz), (w, iy, iz))
    _box(stage, path + "_ym", (cx, cy - iy / 2 - w / 2, cz), (ix + 2 * w, w, iz))
    _box(stage, path + "_yp", (cx, cy + iy / 2 + w / 2, cz), (ix + 2 * w, w, iz))


def _rain(rng, n, z_top, margin, dz):
    """n positions just above z_top, uniform over the tank's floor (inside the margin)."""
    ix, iy, _ = TANK["inner"]
    x = TANK["c"][0] + rng.uniform(-ix / 2 + margin, ix / 2 - margin, n)
    y = TANK["c"][1] + rng.uniform(-iy / 2 + margin, iy / 2 - margin, n)
    return np.column_stack([x, y, z_top + rng.uniform(dz[0], dz[1], n)])


class ParticleSet:
    """World-frame read / write of a PBD particle set on a UsdGeom.PointInstancer (the platform's FluidObject) or a
    UsdGeom.Points, with runtime resizing: the set's mass follows the count (PhysX: particle mass = set mass / count)."""

    def __init__(self, stage, path):
        from pxr import UsdGeom, UsdPhysics

        prim = stage.GetPrimAtPath(path)
        inst = prim.IsA(UsdGeom.PointInstancer)
        g = UsdGeom.PointInstancer(prim) if inst else UsdGeom.Points(prim)
        self.pos_attr = g.GetPositionsAttr() if inst else g.GetPointsAttr()
        self.vel_attr = g.GetVelocitiesAttr()
        self.per_point = g.GetProtoIndicesAttr() if inst else g.GetWidthsAttr()
        M = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0), float)  # p_world = p @ M[:3, :3] + t
        self.R, self.t = M[:3, :3], M[3, :3]
        self.R_inv = np.linalg.inv(self.R)
        self.mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr()
        self.n = len(self.pos_attr.Get())
        self.m_particle = float(self.mass_attr.Get()) / self.n
        sim = prim.GetAttribute("physxParticle:simulationPoints")
        self.sim_attr = sim if sim and sim.HasAuthoredValue() else None

    def pos(self):
        return np.asarray(self.pos_attr.Get(), np.float32).astype(float) @ self.R + self.t

    def vel(self):
        v = self.vel_attr.Get()
        return np.zeros((self.n, 3)) if v is None else np.asarray(v, np.float32).astype(float) @ self.R

    def write(self, P=None, V=None):
        from pxr import Vt

        if P is not None:
            L = np.ascontiguousarray((np.asarray(P, float) - self.t) @ self.R_inv, np.float32)
            self.pos_attr.Set(Vt.Vec3fArray.FromNumpy(L))
            if self.sim_attr is not None:
                self.sim_attr.Set(Vt.Vec3fArray.FromNumpy(L))
        if V is not None:
            self.vel_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.asarray(V) @ self.R_inv, np.float32)))

    def resize(self, P, V):
        from pxr import Vt

        n = len(P)
        old = self.per_point.Get()
        if old is not None and len(old):
            fill = np.full(n, np.asarray(old)[0], np.asarray(old).dtype)
            self.per_point.Set(Vt.IntArray.FromNumpy(fill) if fill.dtype.kind == "i" else Vt.FloatArray.FromNumpy(fill))
        self.write(P, V)
        self.mass_attr.Set(self.m_particle * n)
        self.n = n


class ColaFoam:
    def __init__(self, stage, fluid, cup, recipe, material_path=None, root="/World/cola_foam", others=("/World",)):
        """fluid: the cola's FluidObject (env.cola.upgrade applied); cup: dict(center=(x, y), r_in, r_out, z_bottom,
        z_rim) of the receiving cup (upright, world); recipe: env.cola.recipe.recipe(inst_config); material_path: an
        existing material for the foam (the asset's Cola_Foam.mdl), else a UsdPreviewSurface from the recipe's look;
        others: collider roots the support columns must not touch (the cola's particle system is added)."""
        from omni.physx.scripts import particleUtils, physicsUtils
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdShade

        self.stage, self.cfg = stage, recipe
        F = recipe["foam"]
        self.c = np.asarray(cup["center"], float)
        self.r_in, self.r_out, self.z_bot, self.h = cup["r_in"], cup["r_out"], cup["z_bottom"], cup["z_rim"]
        self.cola = ParticleSet(stage, str(fluid.particle_point_instancer_path))
        self.n_water = self.n_cola = self.cola.n
        mass = float(self.cola.mass_attr.Get())
        self.vp = mass / recipe["liquid"]["density"] / self.n_water  # cola volume per particle
        sp = self.sp = F["spacing"]
        fro = sp / 1.8
        self.rest_off = 2.0 / 1.5 * fro  # particle-rigid rest offset of the foam system
        self.vfp = sp**3  # foam volume per particle
        self.sys_path, self.set_path = f"{root}/system", f"{root}/particles"
        particleUtils.add_physx_particle_system(
            stage, self.sys_path, particle_system_enabled=True, simulation_owner=None,
            contact_offset=2.5 / 1.5 * fro, rest_offset=self.rest_off, particle_contact_offset=2.5 / 1.5 * fro,
            solid_rest_offset=sp / 2, fluid_rest_offset=fro, solver_position_iterations=F["solver_iterations"],
            max_velocity=F["max_velocity"], non_particle_collision_enabled=True, global_self_collision_enabled=True,
        )  # fmt: skip
        particleUtils.add_pbd_particle_material(stage, f"{root}/material", **F["material"])
        physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(self.sys_path), f"{root}/material")
        # reserve: a compact block in a closed tank outside the scene (a sparse grid would put thousands of tiny blobs
        # into the foam's isosurface)
        N = self.N = F["reserve"]
        _closed_box(
            stage, f"{root}/tank", (TANK["c"][0], TANK["c"][1], TANK["floor"] + TANK["inner"][2] / 2), TANK["inner"]
        )
        g = 0.0034
        nx = int((TANK["inner"][0] - 0.008) / g)
        k = np.arange(N)
        P0 = np.column_stack([
            TANK["c"][0] + (k % nx - (nx - 1) / 2) * g, TANK["c"][1] + ((k // nx) % nx - (nx - 1) / 2) * g,
            TANK["floor"] + self.rest_off + 0.0005 + k // (nx * nx) * g,
        ])  # fmt: skip
        pts = UsdGeom.Points.Define(stage, self.set_path)
        pts.CreatePointsAttr().Set(_vec3f(P0))
        pts.CreateVelocitiesAttr().Set(_vec3f(np.zeros_like(P0)))
        pts.CreateWidthsAttr().Set([1.1 * sp] * N)
        particleUtils.configure_particle_set(pts.GetPrim(), self.sys_path, True, True, 0, F["density"] * sp**3 * N, 0.0)
        UsdGeom.Imageable(pts.GetPrim()).MakeInvisible()
        iso_cfg = F["isosurface"]
        iso = PhysxSchema.PhysxParticleIsosurfaceAPI.Apply(stage.GetPrimAtPath(self.sys_path))
        iso.CreateIsosurfaceEnabledAttr(True)
        iso.CreateMaxVerticesAttr(512 * 1024)
        iso.CreateMaxTrianglesAttr(1024 * 1024)
        iso.CreateMaxSubgridsAttr(iso_cfg["max_subgrids"])
        iso.CreateGridSpacingAttr(fro * iso_cfg["grid"])
        iso.CreateSurfaceDistanceAttr(fro * iso_cfg["surface"])
        iso.CreateGridFilteringPassesAttr("GSRS")
        iso.CreateGridSmoothingRadiusAttr(fro * iso_cfg["smoothing"])
        iso.CreateNumMeshSmoothingPassesAttr(iso_cfg["mesh_smoothing_passes"])
        iso.CreateNumMeshNormalSmoothingPassesAttr(iso_cfg["normal_smoothing_passes"])
        look = recipe["look"]
        if material_path is None:
            material_path = f"{root}/Looks/foam"
            fl = look["foam"]
            mat = UsdShade.Material.Define(stage, material_path)
            sh = UsdShade.Shader.Define(stage, material_path + "/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*fl["color"]))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(fl["roughness"])
            # a little self-illumination keeps the foam white in the cup's shade and over the dark cola
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*[fl["emissive"] * c for c in fl["color"]])
            )
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.look = UsdShade.Material(stage.GetPrimAtPath(material_path))
        self.iso_bound = False
        # support
        others = list(others) + [fluid.particle_system_path]
        self.sup = Columns(stage, recipe["support"], cup, self.sys_path, self.set_path, self.rest_off, self.vp, others,
                           f"{root}/support")  # fmt: skip
        # birth points: PhysX diffuse particles of the cola (location only), drawn as faint bubbles in the cup's cola
        d = recipe["diffuse"]
        particleUtils.add_physx_diffuse_particles(
            stage, str(fluid.particle_point_instancer_path), enabled=True, threshold=d["threshold"], lifetime=d["lifetime"],
            max_diffuse_particle_multiplier=d["max_multiplier"],
        )  # fmt: skip
        self.diffuse_path = f"{fluid.particle_system_path}/DiffuseParticles"
        self.bub = UsdGeom.Points.Define(stage, f"{root}/bubbles")
        bm = UsdShade.Material.Define(stage, f"{root}/Looks/bubbles")
        bsh = UsdShade.Shader.Define(stage, f"{root}/Looks/bubbles/Shader")
        bsh.CreateIdAttr("UsdPreviewSurface")
        bsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        bsh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(look["bubbles"]["opacity"])
        bsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.2)
        bm.CreateSurfaceOutput().ConnectToSource(bsh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(self.bub.GetPrim()).Bind(bm)
        # 4 mm grid (cup frame) for the local cola surface used by the removal and the return
        self.fs = 0.004
        self.fm = int(math.ceil(self.r_in / self.fs))
        self.nf = 2 * self.fm
        ax = (np.arange(self.nf) - self.fm + 0.5) * self.fs
        sub = (np.arange(8) + 0.5) / 8 * self.fs - self.fs / 2
        fx = (ax[:, None, None, None] + sub[None, None, :, None]) ** 2 + (
            ax[None, :, None, None] + sub[None, None, None, :]
        ) ** 2
        self.f_area = (fx < self.r_in**2).mean((2, 3)).ravel() * self.fs**2  # cell area inside the cup
        self.ng = int(math.ceil(2 * (self.r_out + 0.02) / sp))  # column-top grid (cells of sp) around the cup
        # drained liquid not yet given back, per column cell (cup frame) and side (0: in the cup, 1: outside)
        self.dc = recipe["drainage"]["cell"]
        self.nd = int(math.ceil(0.30 / self.dc))
        self.bank = np.zeros((2, self.nd * self.nd))
        self.bank_xy = np.zeros((2, self.nd * self.nd, 2))
        self.source = CO2Source(recipe["co2"])
        self.rng = np.random.default_rng(F["seed"])
        self.in_res = np.ones(N, bool)
        self.liq = np.zeros(N)  # liquid carried by each foam particle (m3)
        self.q_t, self.q_xy = np.zeros(0), np.zeros((0, 2))  # births rising to the surface: due time and xy
        self.pend_xy = np.zeros((0, 2))  # births since the last cola edit (where their liquid is taken from)
        self.carry = self.decay_carry = self.rm_carry = 0.0
        self.rm_deficit = self.rm_since = self.ret_since = 0
        self.stats = dict.fromkeys(("spawned", "decayed", "removed", "returned_cup", "returned_out", "resizes",
                                    "resize_not_taken"), 0)  # fmt: skip
        self.drained_ml = self.burst_ml = self.cons_max = 0.0
        self.z_prev = self.t_last = self.resize = None
        self.last_bubbles = np.zeros((0, 3))
        self.rows = []

    # ---- local cola surface on the 4 mm grid ----
    def _fine_cells(self, xy, cxy):
        i = np.clip(np.floor((xy - cxy) / self.fs).astype(int) + self.fm, 0, self.nf - 1)
        return i[:, 0] * self.nf + i[:, 1]

    def _fine_surface(self, Pin, Uz, pc, level_vol):
        from env.cola.support import topk_height

        s = self.cfg["support"]
        keep = ~((Uz < -s["fall_vz"]) & (Pin[:, 2] > level_vol - 0.002))
        k = np.maximum(self.f_area * s["topk_depth"] / self.vp, 3.0)
        h = topk_height(pc[keep], Pin[keep, 2], self.nf * self.nf, k, self.z_bot - 0.001, self.h + 0.04)
        h = h + s["topk_depth"]
        h[self.f_area < 0.25 * self.fs**2] = np.nan  # cells mostly outside the cup
        return h, keep

    # ---- drained liquid ----
    def _bank_add(self, xy, vol, cxy):
        """Drained volume (m3) from foam at xy into its column cell's bank; the rim's outer half drains outside."""
        if not len(vol):
            return
        rel = xy - cxy
        side = (np.hypot(rel[:, 0], rel[:, 1]) > 0.5 * (self.r_in + self.r_out)).astype(int)
        ij = np.clip(np.floor(rel / self.dc).astype(int) + self.nd // 2, 0, self.nd - 1)
        k = ij[:, 0] * self.nd + ij[:, 1]
        np.add.at(self.bank, (side, k), vol)
        np.add.at(self.bank_xy, (side, k), vol[:, None] * rel)

    def _emit(self, hf, level, cxy):
        """Banks holding a group's worth come back as compact discs of new cola particles: in the cup on the local cola
        surface under the column, outside on the table under the foam. Returns positions and the in-cup count."""
        vp, out, n_cup = self.vp, [], 0
        for side in (0, 1):
            for k in np.where(self.bank[side] >= self.cfg["drainage"]["group"] * vp)[0]:
                v = self.bank[side, k]
                n = int(v / vp)
                c = self.bank_xy[side, k] / v
                per = min(n, 37)  # one layer: radius ~3.3 mm
                lay = np.arange(n) // per
                ph = self.rng.random() * 2 * math.pi
                off = HEX[np.arange(n) % per] @ np.array([[math.cos(ph), math.sin(ph)], [-math.sin(ph), math.cos(ph)]])
                rad, rc = float(np.hypot(off[:, 0], off[:, 1]).max()), float(np.hypot(*c))
                if side == 0:
                    lim = self.r_in - 0.0012 - rad
                    if rc > lim:
                        c = c * max(lim, 0.0) / max(rc, 1e-9)
                    xy = c + off
                    rr = np.hypot(xy[:, 0], xy[:, 1])
                    big = rr > self.r_in - 0.0008
                    xy[big] *= ((self.r_in - 0.0008) / rr[big])[:, None]
                    h0 = hf[self._fine_cells((c + cxy)[None], cxy)[0]]
                    z0 = (h0 if np.isfinite(h0) else level) + 0.0004
                    n_cup += n
                else:
                    need = self.r_out + 0.0012 + rad
                    if rc < need:
                        c = c * need / max(rc, 1e-9) if rc > 1e-6 else np.array([need, 0.0])
                    xy = c + off
                    z0 = 0.0008
                out.append(np.column_stack([xy + cxy, z0 + lay * 0.0009]))
                self.bank[side, k] = v - n * vp
                self.bank_xy[side, k] *= self.bank[side, k] / v
        return (np.vstack(out) if out else np.zeros((0, 3))), n_cup

    def _neighbours(self, F, cxy):
        """Foam neighbours of each particle within its 3 x 3 x 3 block of sp cells (dense count grid around the cup)."""
        sp, M, Mz = self.sp, 110, 90
        o = np.array([cxy[0] - M * sp / 2, cxy[1] - M * sp / 2, -0.01])
        i = np.floor((F - o) / sp).astype(np.int64)
        ok = ((i[:, :2] >= 1) & (i[:, :2] < M - 1)).all(1) & (i[:, 2] >= 1) & (i[:, 2] < Mz - 1)
        key = (i[:, 0] * M + i[:, 1]) * Mz + i[:, 2]
        cnt = np.bincount(key[ok], minlength=M * M * Mz)
        kk, s = key[ok], np.zeros(int(ok.sum()), int)
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                for ddz in (-1, 0, 1):
                    s += cnt[kk + (ddx * M + ddy) * Mz + ddz]
        out = np.full(len(F), 99, int)
        out[ok] = s - 1
        return out

    def _take_reserve(self, P, n):
        """The n highest particles of the reserve block (the tank's top)."""
        idx = np.where(self.in_res)[0]
        n = min(n, len(idx))
        return idx[np.argpartition(-P[idx, 2], n - 1)[:n]] if n < len(idx) else idx

    def _park(self, P, V, gone):
        res = np.where(self.in_res)[0]
        top = float(np.percentile(P[res, 2], 99)) if len(res) > 50 else TANK["floor"]
        P[gone] = _rain(self.rng, int(gone.sum()), top, 0.005, (0.004, 0.012))
        V[gone] = 0.0
        self.in_res[gone] = True

    def _births(self, n_new, B, probe, level, cxy, t):
        """Queue n_new births at the birth points B (or around the stream's landing point); each reaches the surface
        after its depth / rise speed."""
        if not len(B) and probe is not None and probe[0] is not None:
            pos, u0 = np.asarray(probe[0], float), np.asarray(probe[1], float)
            hz = max(pos[2] - level, 0.0)
            tf = (u0[2] + math.sqrt(u0[2] ** 2 + 2 * 9.81 * hz)) / 9.81 if hz > 0 else 0.0
            land = pos[:2] + u0[:2] * tf
            rl = np.hypot(*(land - cxy))
            if rl > self.r_in - 0.012:
                land = cxy + (land - cxy) * (self.r_in - 0.012) / max(rl, 1e-9)
            rr, ph = 0.010 * np.sqrt(self.rng.random(64)), self.rng.random(64) * 2 * math.pi
            depth = self.rng.uniform(0.002, max(min(0.015, level - self.z_bot - 0.001), 0.0021), 64)
            B = np.column_stack([land[0] + rr * np.cos(ph), land[1] + rr * np.sin(ph), level - depth])
        if n_new and len(B):
            pick = B[self.rng.integers(0, len(B), n_new)]
            self.q_t = np.r_[self.q_t, t + np.maximum(level - pick[:, 2], 0.0) / self.cfg["co2"]["v_rise"]]
            self.q_xy = np.vstack([self.q_xy, pick[:, :2]])

    def _spawn(self, P, V, act, cxy, t):
        """Births that have reached the surface go in at the bottom of their foam column (the column moves up), at most
        cell_cap per sp cell and update; returns the new particles' indices and xy."""
        F, sp = self.cfg["foam"], self.sp
        due = self.q_t <= t
        if not due.any():
            return np.zeros(0, int), np.zeros((0, 2))
        dxy = self.q_xy[due][np.argsort(self.q_t[due])]
        self.q_t, self.q_xy = self.q_t[~due], self.q_xy[~due]
        cap = min(int(self.in_res.sum()), F["spawn_cap"])
        if len(dxy) > cap:  # the rest waits for the next update
            self.q_t, self.q_xy = np.r_[self.q_t, np.full(len(dxy) - cap, t)], np.vstack([self.q_xy, dxy[cap:]])
            dxy = dxy[:cap]
        q = dxy + self.rng.normal(0.0, F["birth_spread"], dxy.shape)  # bubbles spread as they reach the surface
        rel = q - cxy
        r = np.hypot(rel[:, 0], rel[:, 1])
        m = r > self.r_in - sp
        q[m] = cxy + rel[m] * ((self.r_in - sp) / r[m])[:, None]
        iq = np.clip(np.floor((q - cxy) / sp).astype(int) + self.ng // 2 + 1, 1, self.ng)
        key = iq[:, 0] * (self.ng + 2) + iq[:, 1]
        keep = ranks(key, np.zeros(len(q)), self.rng) < F["cell_cap"]
        if (~keep).any():
            self.q_t = np.r_[self.q_t, np.full(int((~keep).sum()), t + 1e-4)]
            self.q_xy = np.vstack([self.q_xy, dxy[~keep]])
        q, key = q[keep], key[keep]
        # the foam in the cup above the support moves up by the particles inserted under it
        cnt = np.zeros((self.ng + 2) ** 2)
        np.add.at(cnt, key, 1.0)
        ia = np.floor((P[:, :2] - cxy) / sp).astype(int) + self.ng // 2 + 1
        ra = np.hypot(P[:, 0] - cxy[0], P[:, 1] - cxy[1])
        ci = np.where(act & (ra < self.r_in) & (ia >= 1).all(1) & (ia <= self.ng).all(1))[0]
        if len(ci):
            ci = ci[P[ci, 2] > self.sup.support_at(P[ci, :2], cxy) - 0.001]
            P[ci, 2] += cnt[ia[ci, 0] * (self.ng + 2) + ia[ci, 1]] * sp
        zz = self.sup.support_at(q, cxy) + self.rest_off + 0.2 * sp + ranks(key, np.zeros(len(q)), self.rng) * sp
        idx = self._take_reserve(P, len(q))
        P[idx], V[idx] = np.column_stack([q[: len(idx)], zz[: len(idx)]]), 0.0
        self.in_res[idx] = False
        self.liq[idx] = self.cfg["co2"]["phi_liquid"] * self.vfp
        self.stats["spawned"] += len(idx)
        return idx, q[: len(idx)]

    def _remove(self, wp, iin, Pin, pool, pc, hf, n_spawn, new_xy):
        """The new foam's liquid leaves the cup: cola of the top layer under the birth points, never the stream."""
        if n_spawn:
            self.rm_carry += n_spawn * self.cfg["co2"]["phi_liquid"] * self.vfp / self.vp
            self.pend_xy = np.vstack([self.pend_xy, new_xy])
        n_rm = int(self.rm_carry) + self.rm_deficit
        if n_rm <= 0:
            return np.zeros(0, int)
        self.rm_carry -= int(self.rm_carry)
        bxy, self.pend_xy = self.pend_xy, np.zeros((0, 2))
        hc = hf[pc]
        ci = iin[pool & np.isfinite(hc) & (Pin[:, 2] > hc - 0.003)]
        got = []
        if len(ci) and len(bxy):
            per = np.full(len(bxy), n_rm // len(bxy))
            per[self.rng.permutation(len(bxy))[: n_rm - per.sum()]] += 1
            _, nb = cKDTree(wp[ci, :2]).query(bxy, k=int(min(len(ci), max(4 * per.max(), 8))))
            nb = nb.reshape(len(bxy), -1)
            used = np.zeros(len(ci), bool)
            for j in range(len(bxy)):
                c = nb[j][~used[nb[j]]][: per[j]]
                used[c] = True
                got.append(c)
            got = ci[np.concatenate(got)]
        got = np.asarray(got, int)
        if n_rm > len(got):  # the layer under the birth points ran out: the pool's highest particles
            rest = np.setdiff1d(iin[pool], got, assume_unique=True)
            k = min(n_rm - len(got), len(rest))
            if k:
                got = np.r_[got, rest[np.argpartition(-wp[rest, 2], k - 1)[:k]] if k < len(rest) else rest]
        self.rm_deficit = n_rm - len(got)
        self.stats["removed"] += len(got)
        self.rm_since += len(got)
        return got

    def update(self, t, wp, probe=None, cup_xy=None):
        """wp: the cola's world positions as PhysX has just written them; probe: (exit point, exit velocity, flow rate)
        of the stream leaving the vessel (env.water.stream.StreamRenderer: pos, u0, Q); cup_xy: the cup's centre."""
        from pxr import UsdGeom

        cfg = self.cfg
        dt = 0.0 if self.t_last is None else t - self.t_last
        self.t_last = t
        cxy = self.c if cup_xy is None else np.asarray(cup_xy, float)
        if len(wp) != self.n_cola:  # the last resize has not been taken over as written
            self.stats["resize_not_taken"] += 1
        self.n_cola = len(wp)
        # the cup's liquid level: 98th percentile of the pool's heights below the volume level + 8 mm (no stream)
        dx, dy = wp[:, 0] - cxy[0], wp[:, 1] - cxy[1]
        r2 = dx * dx + dy * dy
        iin = np.where((r2 < self.r_in**2) & (wp[:, 2] < self.h + 0.002))[0]
        Pin = wp[iin]
        level_vol = self.z_bot + len(iin) * self.vp / (math.pi * self.r_in**2)
        zp = Pin[Pin[:, 2] < level_vol + 0.008, 2]
        level = (
            float(np.partition(zp, int(0.98 * (len(zp) - 1)))[int(0.98 * (len(zp) - 1))])
            if len(zp) > 200
            else self.z_bot
        )
        spilled = (r2 > self.r_out**2) & (wp[:, 2] < 0.012)
        Uz = np.zeros(len(wp)) if self.z_prev is None or dt <= 0 else (wp[:, 2] - self.z_prev) / dt
        self.z_prev = wp[:, 2].copy()
        self.sup.update(t, Pin, Uz[iin], cxy, level_vol)
        pc = self._fine_cells(Pin[:, :2], cxy)
        hf, pool = self._fine_surface(Pin, Uz[iin], pc, level_vol)
        dp = self.stage.GetPrimAtPath(self.diffuse_path)
        D = UsdGeom.Points(dp).GetPointsAttr().Get() if dp else None
        D = np.asarray(D, np.float32).astype(float).reshape(-1, 3) if D is not None and len(D) else np.zeros((0, 3))
        foam_pts = UsdGeom.Points(self.stage.GetPrimAtPath(self.set_path))
        P = np.asarray(foam_pts.GetPointsAttr().Get(), float)
        V = np.asarray(foam_pts.GetVelocitiesAttr().Get(), float)
        # liquid balance before this update's edits (the reads reflect the last update's edits)
        foam_liq_ml, bank_ml = float(self.liq.sum()) * 1e6, float(self.bank.sum()) * 1e6
        cup_ml, table_ml = len(iin) * self.vp * 1e6, float(spilled.sum()) * self.vp * 1e6
        other_ml = (len(wp) - len(iin) - int(spilled.sum())) * self.vp * 1e6
        cons_err = cup_ml + table_ml + other_ml + foam_liq_ml + bank_ml - self.n_water * self.vp * 1e6
        self.cons_max = max(self.cons_max, abs(cons_err))
        # birth points: diffuse particles inside the cup's liquid
        rd = np.hypot(D[:, 0] - cxy[0], D[:, 1] - cxy[1])
        B = D[(rd < self.r_in - 0.0015) & (D[:, 2] > self.z_bot) & (D[:, 2] < level - 0.001)]
        self.last_bubbles = B
        d_edit = (self.rm_since - self.ret_since) * self.vp
        self.rm_since = self.ret_since = 0
        dF = self.source.foam_volume(len(iin) * self.vp, d_edit, probe, level, cup_ml + foam_liq_ml)
        self.carry += dF / self.vfp
        n_new = int(self.carry)
        self.carry -= n_new
        if n_new:
            self._births(n_new, B, probe, level, cxy, t)
        act = ~self.in_res
        new_idx, new_xy = self._spawn(P, V, act, cxy, t)
        changed = len(new_idx) > 0
        rm_idx = self._remove(wp, iin, Pin, pool, pc, hf, len(new_idx), new_xy)
        # decay: bulk rate 1 / tau, the exposed tops of the foam columns first
        act = ~self.in_res
        ai = np.where(act)[0]
        gone = np.zeros(self.N, bool)
        if dt > 0 and len(ai):
            self.decay_carry += len(ai) * (1.0 - math.exp(-dt / cfg["decay"]["tau"]))
            nd = int(self.decay_carry)
            self.decay_carry -= nd
            if nd > 0:
                key = np.floor((P[ai, 0] - cxy[0]) / self.sp).astype(np.int64) * 100003 + np.floor(
                    (P[ai, 1] - cxy[1]) / self.sp
                ).astype(np.int64)
                o = np.lexsort((self.rng.random(len(ai)), ranks(key, P[ai, 2], self.rng)))
                gone[ai[o[:nd]]] = True
        # drainage of every foam particle that rests on something; isolated or falling bits outside the cup keep their
        # liquid until they land
        dr_cfg = cfg["drainage"]
        if dt > 0:
            di = np.where(~self.in_res & ~gone)[0]
            if len(di):
                Pd = P[di]
                outside = (np.hypot(Pd[:, 0] - cxy[0], Pd[:, 1] - cxy[1]) > self.r_out + 0.006) & (Pd[:, 2] > 0.006)
                air = np.zeros(len(di), bool)
                if outside.any():
                    air[outside] = (self._neighbours(Pd[outside], cxy) <= 2) | (V[di[outside], 2] < -0.1)
                dr = di[~air]
                dL = np.maximum(self.liq[dr] - dr_cfg["phi_dry"] * self.vfp, 0.0) * (
                    1.0 - math.exp(-dt / dr_cfg["tau"])
                )
                self.liq[dr] -= dL
                self._bank_add(P[dr, :2], dL, cxy)
                self.drained_ml += float(dL.sum()) * 1e6
        if gone.any():  # a burst releases what the bubble held
            self._bank_add(P[gone, :2], self.liq[gone], cxy)
            self.burst_ml += float(self.liq[gone].sum()) * 1e6
            self.liq[gone] = 0.0
            self._park(P, V, gone)
            self.stats["decayed"] += int(gone.sum())
            changed = True
        add_pos, n_ret_cup = self._emit(hf, level, cxy)
        self.stats["returned_cup"] += n_ret_cup
        self.stats["returned_out"] += len(add_pos) - n_ret_cup
        self.ret_since += n_ret_cup
        if changed:
            from pxr import Vt

            foam_pts.GetPointsAttr().Set(_vec3f(P))
            foam_pts.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
        # resize the cola set: removed particles leave the arrays, given-back ones are appended at rest
        self.resize = None
        if len(rm_idx) or len(add_pos):
            keep = np.ones(len(wp), bool)
            keep[rm_idx] = False
            WV = self.cola.vel()
            if len(WV) != len(wp):
                WV = np.zeros_like(wp)
            self.cola.resize(np.vstack([wp[keep], add_pos]), np.vstack([WV[keep], np.zeros_like(add_pos)]))
            self.z_prev = np.r_[self.z_prev[keep], add_pos[:, 2]]
            self.resize = (keep, add_pos)
            self.n_cola = int(keep.sum()) + len(add_pos)
            self.stats["resizes"] += 1
        act = ~self.in_res
        Fp = P[act]
        rf = np.hypot(Fp[:, 0] - cxy[0], Fp[:, 1] - cxy[1])
        fin, fspill = rf < self.r_out, rf > self.r_out + 0.5 * self.sp
        top = float(np.percentile(Fp[fin, 2], 98)) if fin.sum() > 10 else None
        row = {
            "t": round(t, 4), "level_mm": round(level * 1e3, 2), "cola_in_cup_ml": round(cup_ml, 2),
            "cola_on_table_ml": round(table_ml, 3), "cola_elsewhere_ml": round(other_ml, 2),
            "foam_liquid_ml": round(foam_liq_ml, 3), "drain_bank_ml": round(bank_ml, 3), "cons_err_ml": round(cons_err, 4),
            "cola_n": int(self.n_cola), "foam_n": int(act.sum()), "foam_in_cup_ml": round(float(fin.sum()) * self.vfp * 1e6, 2),
            "foam_top_vs_rim_mm": None if top is None else round((top - self.h) * 1e3, 2),
            "foam_spilled_ml": round(float(fspill.sum()) * self.vfp * 1e6, 2), "birth_points": int(len(B)),
            "f_release": round(self.source.f_release, 4), "v_imp_eff": round(self.source.v_eff, 3), **self.source.report(),
        }  # fmt: skip
        self.rows.append(row)
        return row

    def update_visuals(self):
        """On rendered steps: the bubbles; the foam isosurface gets its material once PhysX has made it."""
        from pxr import UsdGeom, UsdShade, Vt

        B = self.last_bubbles
        self.bub.GetPointsAttr().Set(_vec3f(B))
        w = self.cfg["look"]["bubbles"]["width"]
        self.bub.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.full(len(B), w, np.float32)))
        if not self.iso_bound:
            prim = self.stage.GetPrimAtPath(self.sys_path + "/Isosurface")
            if prim:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.look)
                UsdGeom.Imageable(prim).MakeVisible()
                UsdGeom.Mesh(prim).CreateDoubleSidedAttr().Set(bool(self.cfg["foam"]["isosurface"]["double_sided"]))
                self.iso_bound = True

    def report(self):
        peak = max((r["foam_in_cup_ml"] + r["foam_spilled_ml"] for r in self.rows), default=0.0)
        top = [r["foam_top_vs_rim_mm"] for r in self.rows if r["foam_top_vs_rim_mm"] is not None]
        return {
            **self.stats, **self.source.report(), "drained_liquid_ml": round(self.drained_ml, 2),
            "burst_liquid_ml": round(self.burst_ml, 2), "drain_bank_end_ml": round(float(self.bank.sum()) * 1e6, 3),
            "cons_err_max_ml": round(self.cons_max, 4), "foam_peak_ml": round(peak, 1),
            "foam_top_vs_rim_max_mm": max(top) if top else None,
            "foam_spilled_max_ml": max((r["foam_spilled_ml"] for r in self.rows), default=0.0),
            "support": self.sup.report(),
        }  # fmt: skip
