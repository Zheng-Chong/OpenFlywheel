"""Real-time pour rendering for PBD water, opt-in on top of a platform FluidObject (the platform loaders are unchanged).

The particles carry the water; what is drawn:
- the airborne stream: a slender-jet surface (env.water.jet1d) with water's real surface tension and viscosity, fed
  by what leaves the pouring vessel: every `every` physics steps, the particles that have just left the vessel's
  bounding box (its metadata aligned_bbox, in the vessel's frame) give the flow rate, the exit point and the exit
  velocity, smoothed over the times on which a vessel's outflow really changes. The jet does not meet colliders, the
  particles do: it is kept on the particles' stream (Jet.anchor: only particles moving with a slice carry it), it
  draws free-flying water only (a slice overlapping a collider is handed over), and it is checked at the instant it
  is drawn; where the particles' column is blocked, splashed, running down a wall or broken up into drops it ends,
  so nothing drawn passes through the cup's rim, a hand or a wall;
- all other water (in the receiving vessel, in a see-through pouring vessel, splashes, spills): the particles' PhysX
  isosurface, copied with the jet's column cut out (it would double the jet), pulled inside the receiver's inner wall
  so two refracting volumes never overlap.
The particles' own isosurface and spheres are hidden. USD is read only on the steps that are drawn or measured.

    r = StreamRenderer(stage, fluid, vessel_path, vessel_bbox, receiver, material_path, dt)
    each physics step i:  sim.step(...); r.step(i, draw=<this step is rendered>)
"""

import math

import numpy as np
from pxr import UsdGeom, Vt

from env.water import jet1d

G = np.array([0.0, 0.0, -9.81])


def _world_matrix(prim):
    """Row-vector 4x4 (p_world = p_local @ M[:3, :3] + M[3, :3])."""
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0), float)


class StreamRenderer:
    def __init__(
        self,
        stage,
        fluid,
        vessel_path,
        vessel_bbox,
        receiver,
        material_path,
        dt,
        every=20,
        root="/World/water_render",
        splash_h=0.0,
        particle_volume=None,
        spacing=0.001,
        tau_q=0.15,
        tau_u=0.4,
    ):
        """vessel_bbox: (min, max) corners in the vessel's frame; receiver: dict(center=(x, y), r_in, z_bottom, z_rim)
        in world; particle_volume, spacing: water volume per particle and particle spacing (env.water.upgrade's
        summary), else the volume from the set's mass at 1000 kg/m^3; splash_h > 0 draws, of the particles' water, only
        the receiver's up to that height above its level (no spills)."""
        from pxr import UsdPhysics, UsdShade

        self.stage, self.fluid, self.dt, self.every, self.splash_h = stage, fluid, dt, every, splash_h
        self.spacing = spacing
        self.vessel = stage.GetPrimAtPath(vessel_path)
        self.lo, self.hi = (np.asarray(v, float) for v in vessel_bbox)
        self.rc = np.asarray(receiver["center"], float)
        self.r_in, self.z_bot, self.z_rim = receiver["r_in"], receiver["z_bottom"], receiver["z_rim"]
        self.r_pool = self.r_in - 0.0003
        n = len(fluid.init_particle_positions)
        if particle_volume is None:
            m = UsdPhysics.MassAPI(fluid.point_instancer.GetPrim()).GetMassAttr().Get()
            particle_volume = float(m) / 1000.0 / n
        self.vp = particle_volume
        self.h_max = 0.5 * float(np.min(self.hi - self.lo))
        self.jet = jet1d.Jet()
        self.meshes = {}
        look = UsdShade.Material(stage.GetPrimAtPath(material_path))
        for nme in ("jet", "pool"):
            m = UsdGeom.Mesh.Define(stage, f"{root}/{nme}")
            m.CreateSubdivisionSchemeAttr("none")
            m.SetNormalsInterpolation("vertex")
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(look)
            self.meshes[nme] = m
        self.iso_path = fluid.particle_system_path + "/Isosurface"
        self.prev = None
        self.Q, self.u0, self.pos = 0.0, None, None
        self.tau_q, self.tau_u = tau_q, tau_u
        self.iso_flip = None
        self.stats = {"t_read": 0.0, "t_jet": 0.0, "t_iso": 0.0, "t_write": 0.0, "max_slices": 0}

    # measurement
    def _particles(self):
        from omni.physx import get_physx_interface

        get_physx_interface().update_transformations(False, True)  # publish the particles (and isosurface) to USD
        P = np.asarray(self.fluid.get_particle_positions()[0], float)
        M = _world_matrix(self.fluid.point_instancer.GetPrim())
        return P @ M[:3, :3] + M[3, :3]

    def _in_vessel(self, P, idx):
        M = _world_matrix(self.vessel)
        loc = (P[idx] - M[3, :3]) @ np.linalg.inv(M[:3, :3])
        return np.all((loc >= self.lo - 0.002) & (loc <= self.hi + 0.002), axis=1)

    def _measure(self, P):
        """Flow out of the vessel and where / how fast it leaves, from the particles that just left its box."""
        T = self.dt * self.every
        if self.prev is None:
            ins = self._in_vessel(P, np.arange(len(P)))
        else:  # water that has left does not come back: test only what was inside
            idx = np.nonzero(self.prev[1])[0]
            ins = np.zeros(len(P), bool)
            if len(idx):
                ins[idx] = self._in_vessel(P, idx)
        if self.prev is not None:
            P0, ins0 = self.prev
            out = ins0 & ~ins
            self.Q += (out.sum() * self.vp / T - self.Q) * min(T / self.tau_q, 1.0)
            if out.sum() >= 3:
                u = ((P[out] - P0[out]) / T - 0.5 * G * T).mean(0)
                p = P0[out].mean(0)
                w = min(T / self.tau_u, 1.0)
                self.u0 = u if self.u0 is None else self.u0 + (u - self.u0) * w
                self.pos = p if self.pos is None else self.pos + (p - self.pos) * w
        self.prev = (P, ins)
        return self.Q

    def _contact(self):
        """Hand over every slice that overlaps a collider (PhysX sphere overlap): water touching a cup, the pouring
        vessel, a hand or the table is drawn by the particles' isosurface, never by the jet. The nozzle's first
        centimetre is exempt (the jet leaves the vessel there)."""
        if not len(self.jet.V):
            return
        import carb
        from omni.physx import get_physx_scene_query_interface

        sq = get_physx_scene_query_interface()
        h = self.jet._geometry()["h"]
        hit = np.array(
            [
                sq.overlap_sphere_any(float(max(0.9 * r, 0.0005)), carb.Float3(*map(float, p)))
                for p, r in zip(self.jet.x, h)
            ],
            bool,
        )
        if self.pos is not None:
            hit &= np.linalg.norm(self.jet.x - self.pos, axis=1) >= 0.01
        self.stats["contact"] = self.stats.get("contact", 0) + int(hit.sum())
        self.jet._remove(hit)

    # isosurface of the water at rest
    def _iso(self, level):
        prim = self.stage.GetPrimAtPath(self.iso_path)
        if not prim:
            return None
        UsdGeom.Imageable(prim).MakeInvisible()
        m = UsdGeom.Mesh(prim)
        V = np.asarray(m.GetPointsAttr().Get() or [], np.float32).astype(float)
        if not len(V):
            return None
        F = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int64).reshape(-1, 3)
        N = m.GetNormalsAttr().Get()
        N = np.asarray(N, np.float32) if N is not None and len(N) == len(V) else None
        rel = V[:, :2] - self.rc
        rr = np.hypot(rel[:, 0], rel[:, 1])
        cup = (rr < self.r_in + 0.001) & (V[:, 2] < self.z_rim)
        Mv = _world_matrix(self.vessel)
        loc = (V - Mv[3, :3]) @ np.linalg.inv(Mv[:3, :3])
        in_vessel = np.all((loc >= self.lo) & (loc <= self.hi), axis=1)
        if self.splash_h:
            ok = (cup & (V[:, 2] < level + self.splash_h)) | in_vessel
        else:
            ok = np.ones(len(V), bool)
        if len(self.jet.V):
            from scipy.spatial import cKDTree

            d, j = cKDTree(self.jet.x).query(V)
            # the particles' column is looser than the jet (lateral rms ~1.1-1.3 jet radii, p90 1.5, against 0.71 for
            # a solid column) and the isosurface stands ~1.4 mm off them: cut out to 2.2 radii + 4 mm
            ok &= ~((d < 2.2 * self.jet.h[j] + 0.004) & (V[:, 2] > level + 0.002) & ~in_vessel)
        if self.iso_flip is None:  # orientation of the closed isosurface, once: refraction needs it outwards
            vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
            self.iso_flip = bool(vol < 0)
        if self.iso_flip:
            F = F[:, ::-1]
            N = -N if N is not None else None
        F = F[ok[F].all(1)]
        used = np.unique(F)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        W = V.copy()
        o = cup & (rr > self.r_pool)
        W[o, :2] = self.rc + rel[o] * (self.r_pool / rr[o])[:, None]
        W[cup, 2] = np.maximum(W[cup, 2], self.z_bot + 0.0003)
        return W[used], (N[used] if N is not None else None), remap[F]

    def _set(self, m, mesh):
        if mesh is None or not len(mesh[2]):
            UsdGeom.Imageable(m).MakeInvisible()
            return
        V, N, F = mesh
        UsdGeom.Imageable(m).MakeVisible()
        m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
        if N is not None:
            m.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(N, np.float32)))
        else:
            m.GetNormalsAttr().Clear()
        m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
        m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(F.reshape(-1), np.int32)))

    def step(self, i, draw=False):
        """Call after physics step i; measures and advances the jet every `every` steps, redraws when draw."""
        import time

        if i % self.every and not draw:
            return
        t0 = time.time()
        P = self._particles()
        t1 = time.time()
        self.stats["t_read"] += t1 - t0
        if i % self.every == 0:
            T = self.dt * self.every
            P0 = self.prev[0] if self.prev is not None else None
            rel = P[:, :2] - self.rc
            in_cup = (np.hypot(rel[:, 0], rel[:, 1]) < self.r_in) & (P[:, 2] < self.z_rim + 0.003)
            self.level = self.z_bot + in_cup.sum() * self.vp / (math.pi * self.r_pool**2)
            # bring the jet up to the particles' time (with the nozzle measured last time), then check it against them:
            # every slice that is drawn has been checked at the instant it is drawn
            self.jet.advance(T, self.level, self.rc, self.r_pool)
            Q = self._measure(P)
            self.jet.set_nozzle(
                self.pos, self.u0 if self.u0 is not None else np.zeros(3), Q if Q > 0.5e-6 else 0.0, self.h_max
            )
            # keep the jet on the particles' stream, which the colliders block, and on free-flying water only
            air = ~self.prev[1] & ~(in_cup & (P[:, 2] < self.level + 0.003)) & (P[:, 2] > 0.002)
            U = (P - P0) / T if P0 is not None else np.zeros_like(P)
            self.jet.anchor(P[air], U[air], self.vp, T, self.spacing, exempt=self.pos)
            self._contact()
            self.jet.h = self.jet._geometry()["h"] if len(self.jet.V) else np.zeros(0)
            self.stats["max_slices"] = max(self.stats["max_slices"], len(self.jet.V))
        t2 = time.time()
        self.stats["t_jet"] += t2 - t1
        if draw:
            level = getattr(self, "level", self.z_bot)
            jm = self.jet.mesh(level=level - 0.004)
            iso = self._iso(level)
            t3 = time.time()
            self.stats["t_iso"] += t3 - t2
            self._set(self.meshes["jet"], jm)
            self._set(self.meshes["pool"], iso)
            self.stats["t_write"] += time.time() - t3
