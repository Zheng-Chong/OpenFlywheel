"""Slender-jet model of a poured water stream, for drawing the stream as a smooth surface.

The PBD particles carry the water (pot, cup, mass balance); the airborne stream between the spout and the cup is drawn
from a one-dimensional slender-jet model (Eggers & Dupont 1994, J. Fluid Mech. 262:205) with the real surface tension
and viscosity of water, fed by the flow rate and exit velocity measured on the particles (env.water.stream).

Lagrangian form: a chain of fluid slices, each with a volume; a slice's radius follows from its volume and its length
along the chain. Along the chain act the capillary pressure sigma * kappa (full curvature of the axisymmetric surface)
and the extensional viscous stress 3 mu dv/ds; gravity acts on every slice. A neck thinner than h_pinch breaks
(pinch-off) and a broken piece flies on as a drop; slices that reach the pool in the cup sink into it.
"""

import math

import numpy as np

SIGMA, RHO, MU = 0.072, 1000.0, 1.0e-3
G = np.array([0.0, 0.0, -9.81])

try:
    from numba import njit
except ImportError:  # the numpy path in Jet.advance is the fallback
    njit = None


def _substeps(x, u, V, conn, wet, ghost, pos, u0, h0, ds, dt_max, t_left, nsub):
    """nsub explicit steps of the slice chain (radii, capillary time-step limit, link forces, integration), in place.
    Returns the time advanced. Same model as Jet._geometry / Jet._accel, written as loops for numba."""
    n = V.shape[0]
    h = np.empty(n)
    hss = np.zeros(n)
    L = np.empty(max(n - 1, 1))
    F = np.empty((n, 3))
    pi = math.pi
    t_used = 0.0
    for _s in range(nsub):
        if t_left - t_used <= 1e-12:
            break
        for k in range(n - 1):
            L[k] = math.sqrt((x[k + 1, 0] - x[k, 0]) ** 2 + (x[k + 1, 1] - x[k, 1]) ** 2 + (x[k + 1, 2] - x[k, 2]) ** 2)
        Lg = 0.0
        if ghost:
            Lg = math.sqrt((pos[0] - x[n - 1, 0]) ** 2 + (pos[1] - x[n - 1, 1]) ** 2 + (pos[2] - x[n - 1, 2]) ** 2)
            Lg = max(Lg, 0.2 * ds)
        for i in range(n):
            hl_ = i > 0 and conn[i - 1]
            gh = ghost and i == n - 1
            hr_ = (i < n - 1 and conn[i]) or gh
            Ll = L[i - 1] if hl_ else 0.0
            Lr = (Lg if gh else L[i]) if hr_ else 0.0
            if not hl_ and not hr_:
                h[i] = (3 * V[i] / (4 * pi)) ** (1.0 / 3.0)
                continue
            wetf = wet[i] and (not hl_) and hr_
            ell = Lr if wetf else 0.5 * (Ll + Lr)
            ell = max(ell, 1e-5)
            hi = math.sqrt(V[i] / (pi * ell))
            if hl_ != hr_ and not wetf:  # a free end is a hemisphere: equivalent cylinder length 2h/3
                for _it in range(3):
                    hi = math.sqrt(V[i] / (pi * max(ell + 2 * hi / 3, 1e-5)))
            h[i] = hi
        om = 0.0
        for i in range(n):
            hss[i] = 0.0
            gh = ghost and i == n - 1
            if i > 0 and conn[i - 1] and ((i < n - 1 and conn[i]) or gh):
                hr = h0 if gh else h[i + 1]
                Lr = Lg if gh else L[i]
                hss[i] = 2 * ((hr - h[i]) / Lr - (h[i] - h[i - 1]) / L[i - 1]) / (L[i - 1] + Lr)
        for k in range(n - 1):
            if conn[k]:
                w = math.sqrt(SIGMA * max(h[k], h[k + 1]) / (2 * RHO)) * (pi / max(L[k], 1e-5)) ** 2
                om = max(om, w)
        if ghost:
            w = math.sqrt(SIGMA * max(h[n - 1], h0) / (2 * RHO)) * (pi / Lg) ** 2
            om = max(om, w)
        dt = min(dt_max, t_left - t_used)
        if om > 0:
            dt = max(min(dt, 0.5 / om), 2e-6)
        F[:, :] = 0.0
        for k in range(n + 1):
            if k < n - 1:
                if not conn[k]:
                    continue
                a, b, Lk = k, k + 1, max(L[k], 1e-5)
                tx, ty, tz = (x[b, 0] - x[a, 0]) / Lk, (x[b, 1] - x[a, 1]) / Lk, (x[b, 2] - x[a, 2]) / Lk
                ha, hb, sa, sb = h[a], h[b], hss[a], hss[b]
                e = ((u[b, 0] - u[a, 0]) * tx + (u[b, 1] - u[a, 1]) * ty + (u[b, 2] - u[a, 2]) * tz) / Lk
            elif k == n and ghost:
                a, b, Lk = n - 1, -1, Lg
                d = math.sqrt((pos[0] - x[a, 0]) ** 2 + (pos[1] - x[a, 1]) ** 2 + (pos[2] - x[a, 2]) ** 2)
                d = max(d, 1e-12)
                tx, ty, tz = (pos[0] - x[a, 0]) / d, (pos[1] - x[a, 1]) / d, (pos[2] - x[a, 2]) / d
                ha, hb, sa, sb = h[a], h0, hss[a], 0.0
                e = ((u0[0] - u[a, 0]) * tx + (u0[1] - u[a, 1]) * ty + (u0[2] - u[a, 2]) * tz) / Lk
            else:
                continue
            hk = 0.5 * (ha + hb)
            hs = (hb - ha) / Lk
            ww = 1 + hs * hs
            p = SIGMA * (1 / (hk * math.sqrt(ww)) - 0.5 * (sa + sb) / ww**1.5)
            T = 2 * pi * SIGMA * hk / math.sqrt(ww) - pi * hk * hk * p + 3 * MU * pi * hk * hk * e
            F[a, 0] += T * tx
            F[a, 1] += T * ty
            F[a, 2] += T * tz
            if b >= 0:
                F[b, 0] -= T * tx
                F[b, 1] -= T * ty
                F[b, 2] -= T * tz
        for i in range(n):
            m = RHO * V[i]
            for c in range(3):
                u[i, c] += (F[i, c] / m + (-9.81 if c == 2 else 0.0)) * dt
                x[i, c] += u[i, c] * dt
        t_used += dt
    return t_used


if njit is not None:
    _substeps_jit = njit(cache=True)(_substeps)
else:
    _substeps_jit = None


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class Jet:
    def __init__(self, ds=1.5e-3, h_pinch=0.1e-3, dt=1e-4):
        self.ds, self.h_pinch, self.dt = ds, h_pinch, dt
        self.x = np.zeros((0, 3))
        self.u = np.zeros((0, 3))
        self.V = np.zeros(0)
        self.conn = np.zeros(0, bool)  # slice i joined to slice i + 1 (older slices first)
        self.wet = np.zeros(0, bool)  # the slice's older neighbour sank into the pool: no end cap there
        self.h = np.zeros(0)
        self.nozzle = None  # (position, velocity, radius, flow rate) while water leaves the spout
        self.fed = False  # the newest slice is joined to the nozzle
        self.acc = 0.0  # volume out of the nozzle since the newest slice was emitted
        self.t_emit = 0.0
        self.absorbed = []
        # anchor(): a slice needs min_support x the particles a full column would put around it, laterally within
        # max_spread x its radius (+ 2 spacings); anchor_stats records why slices left
        self.min_support, self.max_spread, self.max_rel_speed = 0.2, 1.2, 0.3
        self.anchor_stats = {"kept": 0, "few": 0, "scattered": 0, "moving_apart": 0, "support": [], "lat_over_h": []}

    def set_nozzle(self, pos, u0, Q, h_max):
        if pos is None or Q <= 0:
            self.nozzle, self.fed = None, False
            return
        u0 = np.asarray(u0, float)
        h0 = min(math.sqrt(Q / (math.pi * max(np.linalg.norm(u0), 0.05))), h_max)
        self.nozzle = (np.asarray(pos, float), u0, h0, Q)

    # geometry: radius, end types, neighbours
    def _geometry(self):
        x, V, n = self.x, self.V, len(self.V)
        L = np.linalg.norm(np.diff(x, axis=0), axis=1)
        has_l = np.zeros(n, bool)
        has_r = np.zeros(n, bool)
        has_l[1:], has_r[:-1] = self.conn, self.conn
        Ll, Lr = np.zeros(n), np.zeros(n)
        Ll[1:], Lr[:-1] = L, L
        xl, xr = x.copy(), x.copy()
        xl[1:], xr[:-1] = x[:-1], x[1:]
        ghost = self.nozzle is not None and self.fed and n > 0
        if ghost:
            pos = self.nozzle[0]
            has_r[-1] = True
            Lr[-1] = max(np.linalg.norm(pos - x[-1]), 0.2 * self.ds)
            xr[-1] = pos
        wet_front = self.wet & ~has_l & has_r
        front = ~has_l & has_r & ~wet_front
        back = has_l & ~has_r
        iso = ~has_l & ~has_r
        ell = 0.5 * (Ll * has_l + Lr * has_r)
        ell[wet_front] = Lr[wet_front]
        ell = np.maximum(ell, 1e-5)
        h = np.sqrt(V / (math.pi * ell))
        ends = front | back
        for _ in range(3):  # a free end is a hemisphere: equivalent cylinder length 2h/3
            h[ends] = np.sqrt(V[ends] / (math.pi * np.maximum(ell[ends] + 2 * h[ends] / 3, 1e-5)))
        h[iso] = np.cbrt(3 * V[iso] / (4 * math.pi))
        hl, hr = h.copy(), h.copy()
        hl[1:], hr[:-1] = h[:-1], h[1:]
        if ghost:
            hr[-1] = self.nozzle[2]
        return dict(
            L=L,
            has_l=has_l,
            has_r=has_r,
            Ll=Ll,
            Lr=Lr,
            xl=xl,
            xr=xr,
            h=h,
            hl=hl,
            hr=hr,
            front=front,
            back=back,
            iso=iso,
            wet_front=wet_front,
            ghost=ghost,
        )

    def _accel(self, g):
        x, u, V, n = self.x, self.u, self.V, len(self.V)
        h, hl, hr, Ll, Lr = g["h"], g["hl"], g["hr"], g["Ll"], g["Lr"]
        both = g["has_l"] & g["has_r"]
        hss = np.zeros(n)  # second derivative of the radius along the chain (0 at the ends)
        if both.any():
            S = Ll[both] + Lr[both]
            hss[both] = 2 * ((hr[both] - h[both]) / Lr[both] - (h[both] - hl[both]) / Ll[both]) / S

        def tension(ha, hb, sa, sb, ua, ub, t, L):
            """Axial force carried by a cross-section between two slices (a pull when positive): the surface film
            2 pi sigma h cos(alpha) minus the capillary pressure sigma * kappa over the section, plus the extensional
            viscous stress; kappa (full curvature) is taken at the section itself."""
            hk = 0.5 * (ha + hb)
            hs = (hb - ha) / L
            w = 1 + hs * hs
            p = SIGMA * (1 / (hk * np.sqrt(w)) - 0.5 * (sa + sb) / w**1.5)
            e = np.einsum("ij,ij->i", ub - ua, t) / L
            return 2 * math.pi * SIGMA * hk / np.sqrt(w) - math.pi * hk * hk * p + 3 * MU * math.pi * hk * hk * e

        p = hss

        # forces act pairwise across the links, so a piece cannot push itself along
        F = np.zeros((n, 3))
        k = np.nonzero(self.conn)[0]
        if len(k):
            t = _unit(x[k + 1] - x[k])
            Lk = np.maximum(g["L"][k], 1e-5)
            T = tension(h[k], h[k + 1], p[k], p[k + 1], u[k], u[k + 1], t, Lk)[:, None] * t
            np.add.at(F, k, T)
            np.add.at(F, k + 1, -T)
        if g["ghost"]:
            pos, u0, h0, _ = self.nozzle
            t = _unit(pos - x[-1])[None]
            F[-1] += (
                tension(h[-1:], np.array([h0]), p[-1:], np.zeros(1), u[-1:], u0[None], t, np.array([g["Lr"][-1]]))[0]
                * t[0]
            )
        return F / (RHO * V)[:, None] + G

    def _emit(self, dt):
        if self.nozzle is None:
            return
        pos, u0, h0, Q = self.nozzle
        self.acc += Q * dt
        self.t_emit += dt
        n = len(self.V)
        # one slice per ds of outflow; a head that retracts (Taylor-Culick) gathers them by merging
        if n and self.fed and self.t_emit < self.ds / max(np.linalg.norm(u0), 0.05):
            return
        self.t_emit = 0.0
        joined = bool(n and self.fed)
        self.x = np.vstack([self.x, pos])
        self.u = np.vstack([self.u, u0])
        self.V = np.append(self.V, max(self.acc, 1e-12))
        self.wet = np.append(self.wet, False)
        if n:
            self.conn = np.append(self.conn, joined)
        self.acc, self.fed = 0.0, True

    def _remove(self, kill, sunk=None):
        """Drop the slices in kill. sunk (a subset): those that sank into the pool; the slice after one of them ends in
        the water (drawn on down into it, no cap). Slices handed over to the particles, or dropped as fragments, leave
        a free end (a cap): drawing it down to the pool would make a column out of nothing."""
        if not kill.any():
            return
        keep = ~kill
        wet = self.wet.copy()
        if sunk is not None:
            wet[1:] |= sunk[:-1] & self.conn
        if self.fed and kill[-1]:
            self.fed = False
        idx = np.nonzero(keep)[0]
        conn = (np.diff(idx) == 1) & self.conn[idx[:-1]] if len(idx) > 1 else np.zeros(0, bool)
        self.x, self.u, self.V, self.wet, self.conn = self.x[idx], self.u[idx], self.V[idx], wet[idx], conn

    def _remesh(self, g):
        L = g["L"]
        long_ = np.nonzero(self.conn & (L > 2 * self.ds))[0]
        if len(long_):
            V = self.V
            vnew = 0.25 * (V[long_] + V[long_ + 1])
            V2 = V.copy()
            np.subtract.at(V2, long_, 0.25 * V[long_])
            np.subtract.at(V2, long_ + 1, 0.25 * V[long_ + 1])
            xm = 0.5 * (self.x[long_] + self.x[long_ + 1])
            um = 0.5 * (self.u[long_] + self.u[long_ + 1])
            self.x = np.insert(self.x, long_ + 1, xm, axis=0)
            self.u = np.insert(self.u, long_ + 1, um, axis=0)
            self.V = np.insert(V2, long_ + 1, vnew)
            self.wet = np.insert(self.wet, long_ + 1, False)
            self.conn = np.insert(self.conn, long_ + 1, True)
            return
        for _ in range(50):  # merge the newer slice of a collapsed link into the older one
            L = np.linalg.norm(np.diff(self.x, axis=0), axis=1)
            short = np.nonzero(self.conn & (L < 0.5 * self.ds))[0]
            if self.fed and len(short) and short[-1] == len(self.V) - 2:
                short = short[:-1]  # the newest slice is still filling from the nozzle
            if not len(short):
                break
            k = int(short[0])
            w = self.V[k] + self.V[k + 1]
            self.x[k] = (self.V[k] * self.x[k] + self.V[k + 1] * self.x[k + 1]) / w
            self.u[k] = (self.V[k] * self.u[k] + self.V[k + 1] * self.u[k + 1]) / w
            self.V[k] = w
            self.x, self.u, self.V = np.delete(self.x, k + 1, 0), np.delete(self.u, k + 1, 0), np.delete(self.V, k + 1)
            self.wet = np.delete(self.wet, k + 1)
            self.conn = np.delete(self.conn, k)  # slice k now links to what k + 1 linked to

    def _sink(self, level, cup_c, cup_r):
        kill = self.x[:, 2] < 0.0
        if level is not None:
            r = np.hypot(self.x[:, 0] - cup_c[0], self.x[:, 1] - cup_c[1])
            pool = (r < cup_r) & (self.x[:, 2] < level)
            if pool.any():  # what lands in the pool drives its waves (Pool.step)
                self.absorbed.append(np.column_stack([self.x[pool, :2], self.V[pool], self.u[pool, 2]]))
            kill |= pool
            self._remove(kill, sunk=pool)
            return
        self._remove(kill)

    def anchor(self, P, U, vp, T, spacing, tau=0.02, exempt=None):
        """Keep the drawn stream on the particles' stream (the particles meet the scene's colliders, the jet does not).
        P, U: positions and velocities of the airborne particles; vp: water volume per particle. A slice with enough
        particles around it that move with it (within max_rel_speed of its speed) in a coherent column is pulled
        sideways (position and velocity, time constant tau) onto their centre line; a slice whose particles are missing,
        moving their own way or scattered (blocked by a rim, splashed, broken up into drops) leaves the jet: the
        particles' isosurface draws the water there. `exempt` (a point): slices within 1 cm of it (the
        nozzle, where the column is still forming) are kept. Returns the number of slices handed over."""
        n = len(self.V)
        if not n:
            return 0
        h = self._geometry()["h"]
        ok = np.zeros(n, bool)
        if len(P) >= 3:
            from scipy.spatial import cKDTree

            tree = cKDTree(P)
            R = np.maximum(2.5 * h, 4 * spacing)
            w = 1.0 - math.exp(-T / tau)
            st = self.anchor_stats
            for i, nb in enumerate(tree.query_ball_point(self.x, R)):
                hh = max(h[i], spacing)  # a particle column is at least a particle thick: sparse spray is no column
                expected = math.pi * hh**2 * 2 * math.sqrt(max(R[i] ** 2 - hh**2, 0.0)) / vp
                need = max(3, self.min_support * expected)
                # only particles moving with the slice carry it: drops gone their own way, water stopped or turned by
                # a rim, running down a wall, are near it but are not its column
                nb = np.asarray(nb, int)
                if len(nb):
                    rel_v = np.linalg.norm(U[nb] - self.u[i], axis=1)
                    with_it = rel_v < self.max_rel_speed * np.linalg.norm(self.u[i]) + 0.1
                    if len(nb) >= need and with_it.sum() < need:
                        st["moving_apart"] += 1
                    nb = nb[with_it]
                st["support"].append(len(nb) / max(expected, 1e-9))
                if len(nb) < need:
                    st["few"] += 1
                    continue
                q = P[nb]
                c = q.mean(0)
                t = _unit(self.u[i]) if np.linalg.norm(self.u[i]) > 1e-6 else np.array([0.0, 0.0, -1.0])
                d = q - c
                lat = d - np.outer(d @ t, t)
                rms = math.sqrt(float((lat * lat).sum(1).mean()))
                st["lat_over_h"].append(rms / h[i])
                if rms > self.max_spread * h[i] + 2 * spacing:
                    st["scattered"] += 1
                    continue  # scattered: blocked or splashing
                st["kept"] += 1
                ok[i] = True
                dx = c - self.x[i]
                self.x[i] += w * (dx - (dx @ t) * t)
                du = U[nb].mean(0) - self.u[i]
                self.u[i] += w * (du - (du @ t) * t)
        if exempt is not None:
            ok |= np.linalg.norm(self.x - np.asarray(exempt), axis=1) < 0.01
        self._remove(~ok)
        return int((~ok).sum())

    def take_absorbed(self):
        """Slices that sank into the pool since the last call: rows (x, y, volume, vertical velocity)."""
        a = np.vstack(self.absorbed) if self.absorbed else np.zeros((0, 4))
        self.absorbed = []
        return a

    def h_resolve(self):
        """Thinnest column the slices can carry. Rayleigh-Plateau breaks a thread fastest at a wavelength of 9 radii,
        within ~sqrt(rho h^3 / sigma) (about 1 ms at 0.5 mm): below ds / 3 the chain cannot resolve that wave and would
        keep an unbroken thread, so such slices are cut loose as drops (as the thread really breaks)."""
        return max(self.h_pinch, self.ds / 3)

    def _topology(self):
        """Negligible fragments go; a slice thinner than h_resolve() is a pinched neck, cut loose as a satellite; links are
        split or merged to keep the slices about ds apart."""
        self._remove(self.V < 4 / 3 * math.pi * (0.5 * self.h_pinch) ** 3)
        if not len(self.V):
            return
        g = self._geometry()
        neck = np.nonzero((g["has_l"] | g["has_r"]) & ~g["iso"] & (g["h"] < self.h_resolve()))[0]
        if self.fed:
            neck = neck[neck != len(self.V) - 1]
        if len(neck):
            for i in neck:
                if i > 0:
                    self.conn[i - 1] = False
                if i < len(self.conn):
                    self.conn[i] = False
            g = self._geometry()
        self._remesh(g)

    def advance(self, T, level=None, cup_c=None, cup_r=None, nsub=10):
        """Advance by T seconds; slices below the pool level inside the cup sink, slices under the table vanish."""
        if _substeps_jit is None:
            return self._advance_numpy(T, level, cup_c, cup_r)
        t, last = 0.0, min(self.dt, T)
        while t < T - 1e-12:
            self._emit(last)
            if not len(self.V):
                last = min(self.dt * nsub, T - t)
                t += last
                continue
            ghost = self.nozzle is not None and self.fed
            pos, u0, h0 = (self.nozzle[0], self.nozzle[1], self.nozzle[2]) if ghost else (np.zeros(3), np.zeros(3), 1.0)
            self.x, self.u = np.ascontiguousarray(self.x), np.ascontiguousarray(self.u)
            last = _substeps_jit(
                self.x, self.u, self.V, self.conn, self.wet, ghost, pos, u0, h0, self.ds, self.dt, T - t, nsub
            )
            t += last
            self._sink(level, cup_c, cup_r)
            if len(self.V):
                self._topology()
        self.h = self._geometry()["h"] if len(self.V) else np.zeros(0)

    def _advance_numpy(self, T, level=None, cup_c=None, cup_r=None):
        t, dt, it = 0.0, min(self.dt, T), 0
        while t < T - 1e-12:
            self._emit(dt)
            if not len(self.V):
                t += dt
                continue
            g = self._geometry()
            dt = min(self.dt, T - t)
            # explicit stability of the capillary term: omega ~ sqrt(sigma h / 2 rho) (pi / L)^2
            k = np.nonzero(self.conn)[0]
            hm = np.maximum(g["h"][k], g["h"][k + 1])
            Lk = g["L"][k]
            if g["ghost"]:
                hm = np.append(hm, max(g["h"][-1], self.nozzle[2]))
                Lk = np.append(Lk, g["Lr"][-1])
            if len(hm):
                om = np.sqrt(SIGMA * hm / (2 * RHO)) * (math.pi / np.maximum(Lk, 1e-5)) ** 2
                dt = max(min(dt, 0.5 / float(om.max())), 2e-6)
            t += dt
            it += 1
            self.u += self._accel(g) * dt
            self.x += self.u * dt
            self._sink(level, cup_c, cup_r)
            if not len(self.V) or (it % 5 and t < T - 1e-12):
                continue
            # negligible fragments go; a slice thinner than h_resolve() is a pinched neck: it is cut loose as a satellite
            self._remove(self.V < 4 / 3 * math.pi * (0.5 * self.h_pinch) ** 3)
            if not len(self.V):
                continue
            g = self._geometry()
            neck = np.nonzero((g["has_l"] | g["has_r"]) & ~g["iso"] & (g["h"] < self.h_resolve()))[0]
            if self.fed:
                neck = neck[neck != len(self.V) - 1]
            if len(neck):
                for i in neck:
                    if i > 0:
                        self.conn[i - 1] = False
                    if i < len(self.conn):
                        self.conn[i] = False
                g = self._geometry()
            self._remesh(g)
        self.h = self._geometry()["h"] if len(self.V) else np.zeros(0)

    # drawing
    def mesh(self, n_theta=32, level=None):
        """Closed tube meshes of all pieces (V, N, F): outward normals, counter-clockwise faces."""
        if not len(self.V):
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), int)
        g = self._geometry()
        h = g["h"]
        starts = [0] + [i + 1 for i in np.nonzero(~self.conn)[0]]
        ends = [i for i in np.nonzero(~self.conn)[0]] + [len(self.V) - 1]
        Vs, Ns, Fs, off = [], [], [], 0
        for s, e in zip(starts, ends):
            rings = self._chain_rings(s, e, h, level)
            v, nn, f = _sweep(rings, n_theta)
            Vs.append(v)
            Ns.append(nn)
            Fs.append(f + off)
            off += len(v)
        return np.vstack(Vs), np.vstack(Ns), np.vstack(Fs)

    def _chain_rings(self, s, e, h, level):
        """Rings (centre, radius, tangent, a_t, a_r) along one piece; normal = a_t * tangent + a_r * radial."""
        x = self.x[s : e + 1]
        r = h[s : e + 1]
        m = 6
        if len(x) == 1:  # a drop
            t = _unit(self.u[s]) if np.linalg.norm(self.u[s]) > 1e-6 else np.array([0, 0, 1.0])
            al = np.linspace(-math.pi / 2, math.pi / 2, 2 * m + 1)
            return [
                (x[0] + t * r[0] * math.sin(b), max(r[0] * math.cos(b), 1e-7), t, math.sin(b), math.cos(b)) for b in al
            ]
        T = np.empty_like(x)
        T[1:-1] = _unit(x[2:] - x[:-2])
        T[0], T[-1] = _unit(x[1] - x[0]), _unit(x[-1] - x[-2])
        rings = []
        if self.wet[s]:  # down into the pool, then closed (the pool hides the end)
            depth = 0.002 if level is None else max(x[0, 2] - level + 0.0015, 0.0015)
            c = x[0] - T[0] * depth / max(abs(T[0, 2]), 0.3)
            rings += [(c, 1e-7, T[0], -1.0, 0.0), (c, r[0], T[0], 0.0, 1.0)]
        else:
            for b in np.linspace(math.pi / 2, 0, m + 1)[:-1]:
                rings.append(
                    (x[0] - T[0] * r[0] * math.sin(b), max(r[0] * math.cos(b), 1e-7), T[0], -math.sin(b), math.cos(b))
                )
        rings += [(x[i], r[i], T[i], 0.0, 1.0) for i in range(len(x))]
        if e == len(self.V) - 1 and self.fed and self.nozzle is not None:  # into the spout, then closed
            pos, _, h0, _ = self.nozzle
            tn = _unit(pos - x[-1])
            rings += [
                (pos, h0, tn, 0.0, 1.0),
                (pos + tn * 0.003, h0, tn, 0.0, 1.0),
                (pos + tn * 0.003, 1e-7, tn, 1.0, 0.0),
            ]
        else:
            for b in np.linspace(0, math.pi / 2, m + 1)[1:]:
                rings.append(
                    (
                        x[-1] + T[-1] * r[-1] * math.sin(b),
                        max(r[-1] * math.cos(b), 1e-7),
                        T[-1],
                        math.sin(b),
                        math.cos(b),
                    )
                )
        return rings


def _sweep(rings, n_theta):
    th = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)
    V, N = [], []
    Nv = None
    for c, r, t, at, ar in rings:
        if Nv is None:
            a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
            Nv = _unit(a - (a @ t) * t)
        else:
            Nv = _unit(Nv - (Nv @ t) * t)
        Bv = np.cross(t, Nv)
        er = np.cos(th)[:, None] * Nv + np.sin(th)[:, None] * Bv
        V.append(c + r * er)
        N.append(_unit(at * t + ar * er))
    V, N = np.vstack(V), np.vstack(N)
    F = []
    k = len(rings)
    j = np.arange(n_theta)
    jn = (j + 1) % n_theta
    for i in range(k - 1):
        a, b, c, d = i * n_theta + j, i * n_theta + jn, (i + 1) * n_theta + jn, (i + 1) * n_theta + j
        F.append(np.stack([a, b, c], 1))
        F.append(np.stack([a, c, d], 1))
    return V, N, np.vstack(F)


def pool_mesh(c, r, z0, z1, n=96):
    """Closed cylinder of water in the cup (V, N, F), flat surface at z1."""
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], 1)
    er = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    top = np.column_stack([ring, np.full(n, z1)])
    bot = np.column_stack([ring, np.full(n, z0)])
    V = np.vstack([[c[0], c[1], z1], top, top, bot, bot, [c[0], c[1], z0]])
    N = np.vstack([[0, 0, 1], np.tile([0, 0, 1.0], (n, 1)), er, er, np.tile([0, 0, -1.0], (n, 1)), [0, 0, -1]])
    j = np.arange(n)
    jn = (j + 1) % n
    T0, S1, S0, B0, BC = 1, 1 + n, 1 + 2 * n, 1 + 3 * n, 1 + 4 * n
    F = np.vstack(
        [
            np.stack([0 * j, T0 + j, T0 + jn], 1),
            np.stack([S0 + j, S0 + jn, S1 + jn], 1),
            np.stack([S0 + j, S1 + jn, S1 + j], 1),
            np.stack([BC + 0 * j, B0 + jn, B0 + j], 1),
        ]
    )
    return V, N, F


def _lap(a, mask, dx, out):
    """5-point Laplacian over the wetted cells; a neighbour outside counts as the cell itself (zero-flux wall)."""
    n, m = a.shape
    for i in range(n):
        for j in range(m):
            if not mask[i, j]:
                out[i, j] = 0.0
                continue
            c = a[i, j]
            s = 0.0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                s += a[ii, jj] if 0 <= ii < n and 0 <= jj < m and mask[ii, jj] else c
            out[i, j] = (s - 4 * c) / (dx * dx)


def _pool_steps(eta, eta_t, mask, p_ext, H, dx, gamma, dt, nsteps, lap1, phi, lap2):
    """Linear waves on a layer of depth H with gravity and surface tension, forced by a surface pressure, in place:
    eta_tt = H lap(g eta - (sigma / rho) lap(eta) + p_ext / rho) + 2 nu lap(eta_t) - gamma eta_t
    (2 nu k^2: the viscous decay of a wave of wavenumber k; gamma: the slower, depth-wide losses)."""
    n, m = eta.shape
    nu2 = 2 * MU / RHO
    for _ in range(nsteps):
        _lap(eta, mask, dx, lap1)
        for i in range(n):
            for j in range(m):
                phi[i, j] = 9.81 * eta[i, j] - SIGMA / RHO * lap1[i, j] + p_ext[i, j] / RHO
        _lap(phi, mask, dx, lap2)
        _lap(eta_t, mask, dx, lap1)
        for i in range(n):
            for j in range(m):
                if mask[i, j]:
                    eta_t[i, j] += (H * lap2[i, j] + nu2 * lap1[i, j] - gamma * eta_t[i, j]) * dt
                    eta[i, j] += eta_t[i, j] * dt


if njit is not None:
    _lap = njit(cache=True)(_lap)
    _pool_steps = njit(cache=True)(_pool_steps)


def _vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return _unit(N)


class Pool:
    """The water in the cup: its mean level comes from the particles (the jet carries its volume in below the surface,
    so it raises the level, not a local bump); on top, small waves (gravity and capillary, reflected by the glass,
    damped) driven by the jet's momentum flux, which presses a crater (depth capped at d_max: linear waves cannot
    carry the real, deep, air-entraining crater). A static meniscus climbs the glass (contact angle theta)."""

    def __init__(self, c, R, z0, n=56, gamma=3.0, a=0.002, d_max=0.003, theta_deg=20.0, tau_p=0.03):
        self.c, self.R, self.z0 = np.asarray(c, float), R, z0
        self.dx = 2 * R / (n - 1)
        ax = np.linspace(-R, R, n)
        self.X, self.Y = np.meshgrid(ax, ax, indexing="ij")
        self.mask = np.hypot(self.X, self.Y) <= R - 0.3 * self.dx
        from scipy.ndimage import distance_transform_edt

        self.near = distance_transform_edt(~self.mask, return_distances=False, return_indices=True)
        self.eta, self.eta_t, self.p = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        self.work = [np.zeros((n, n)) for _ in range(3)]
        self.gamma, self.a, self.d_max, self.tau_p = gamma, a, d_max, tau_p
        lc = math.sqrt(SIGMA / (RHO * 9.81))
        self.lc, self.h_m = lc, lc * math.sqrt(2 * (1 - math.sin(math.radians(theta_deg))))

    def step(self, T, level, absorbed):
        H = max(level - self.z0, 0.0)
        p_new = np.zeros_like(self.p)
        if len(absorbed) and H > 0.002:
            for x, y, v, w in absorbed:
                g = np.exp(-((self.X - (x - self.c[0])) ** 2 + (self.Y - (y - self.c[1])) ** 2) / (2 * self.a**2))
                g *= self.mask
                s = g.sum() * self.dx**2
                if s > 0:
                    p_new += RHO * v * abs(w) / T * g / s
            p_new = np.minimum(p_new, RHO * 9.81 * self.d_max)
        self.p += (p_new - self.p) * min(T / self.tau_p, 1.0)
        if H < 0.002:
            self.eta[:] = 0.0
            self.eta_t[:] = 0.0
            return
        cg = math.sqrt(9.81 * H)
        om = max(math.sqrt(H * SIGMA / RHO) * 8 / self.dx**2, cg * math.sqrt(8) / self.dx)
        nsteps = max(1, int(math.ceil(T / (0.8 / om))))
        _pool_steps(self.eta, self.eta_t, self.mask, self.p, H, self.dx, self.gamma, T / nsteps, nsteps, *self.work)

    def height(self, x, y):
        """Surface height above the mean level at points (cup frame), bilinear, plus the meniscus."""
        e = self.eta[tuple(self.near)]
        n = e.shape[0]
        fi = np.clip((x + self.R) / self.dx, 0, n - 1.001)
        fj = np.clip((y + self.R) / self.dx, 0, n - 1.001)
        i, j = fi.astype(int), fj.astype(int)
        u, v = fi - i, fj - j
        h = (
            e[i, j] * (1 - u) * (1 - v)
            + e[i + 1, j] * u * (1 - v)
            + e[i, j + 1] * (1 - u) * v
            + e[i + 1, j + 1] * u * v
        )
        return h + self.h_m * np.exp(-(self.R - np.hypot(x, y)) / self.lc)

    def mesh(self, level, nr=30, nt=128):
        """Closed water body in the cup (V, N, F): waved surface, side against the glass, bottom."""
        th = np.linspace(0, 2 * math.pi, nt, endpoint=False)
        rr = self.R * (np.arange(1, nr + 1) / nr) ** 0.7  # denser towards the meniscus
        px = np.concatenate([[0.0], (rr[:, None] * np.cos(th)).ravel()])
        py = np.concatenate([[0.0], (rr[:, None] * np.sin(th)).ravel()])
        top = np.column_stack([px + self.c[0], py + self.c[1], level + self.height(px, py)])
        j = np.arange(nt)
        jn = (j + 1) % nt
        F = [np.stack([0 * j, 1 + j, 1 + jn], 1)]
        for k in range(nr - 1):
            a, b = 1 + k * nt, 1 + (k + 1) * nt
            F += [np.stack([a + j, b + j, b + jn], 1), np.stack([a + j, b + jn, a + jn], 1)]
        F = np.vstack(F)
        Nt = _vertex_normals(top, F)
        rim = top[-nt:]
        er = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
        bot = np.column_stack([rim[:, :2], np.full(nt, self.z0)])
        n0 = len(top)
        S1, S0, BC = n0, n0 + nt, n0 + 2 * nt
        V = np.vstack([top, rim, bot, [[self.c[0], self.c[1], self.z0]], bot])
        N = np.vstack([Nt, er, er, [[0, 0, -1.0]], np.tile([0, 0, -1.0], (nt, 1))])
        B0 = BC + 1
        F = np.vstack(
            [
                F,
                np.stack([S0 + j, S0 + jn, S1 + jn], 1),
                np.stack([S0 + j, S1 + jn, S1 + j], 1),
                np.stack([BC + 0 * j, B0 + jn, B0 + j], 1),
            ]
        )
        return V, N, F
