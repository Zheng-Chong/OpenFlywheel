"""How much foam a pour makes: the CO2 that leaves the cola as it arrives in the cup.

PhysX has no gas phase, so this is the one hand-written source term, from the literature (recipe SOURCES):
    dG = f_release(v_imp) x co2_volumes x dV_in            (ml of CO2 at STP)
dV_in is the cola arriving in the cup (its volume change, corrected for what the foam took out or gave back);
f_release goes linearly from the tilted pour's 0.18 (impact speed <= 0.5 m/s) to the vertical pour's 0.29 (>= 1.5 m/s)
(Liger-Belair et al. 2010), with the impact speed v_imp = sqrt(u_exit^2 + 2 g (z_exit - level)) of the stream leaving
the vessel, flow-weighted over the last 0.2 s. The release is capped by the CO2 still dissolved in the cola that has
reached the cup. The bubble share f_bubble of it becomes foam of liquid fraction phi_liquid:
    dF = f_bubble x dG x (T / 273.15 K) / (1 - phi_liquid)  (m^3 of foam)
"""

import math

import numpy as np


class CO2Source:
    def __init__(self, cfg):
        """cfg: the recipe's `co2` block."""
        self.cfg = cfg
        self.released = 0.0  # ml of CO2 (STP)
        self.bubbles = 0.0
        self.v_prev = None
        self.dv_hist, self.qv_hist = [], []
        self.v_eff = 0.0
        self.f_release = None

    def foam_volume(self, v_in, d_edit, probe, level, liquid_ml):
        """Foam volume (m^3) formed since the last call.
        v_in: cola volume in the cup (m^3); d_edit: cola volume our code took out of (> 0) or gave back to the cup since
        the last call; probe: (exit point, exit velocity, flow rate in m^3/s) of the stream, or None; level: the cup's
        liquid level (m); liquid_ml: cola that has reached the cup, the foam's liquid included (ml)."""
        c = self.cfg
        dv = 0.0 if self.v_prev is None else max(v_in - self.v_prev + d_edit, 0.0) * 1e6  # ml arriving
        self.v_prev = v_in
        self.dv_hist = (self.dv_hist + [dv])[-c["arrival_smooth"] :]
        dv = float(np.mean(self.dv_hist))
        if probe is not None and probe[0] is not None and probe[2] > 0.5e-6:
            pos, u0, q = probe
            v = math.sqrt(float(np.dot(u0, u0)) + 2 * 9.81 * max(float(pos[2]) - level, 0.0))
            self.qv_hist.append((q, v))
        self.qv_hist = self.qv_hist[-c["vimp_window"] :]
        if self.qv_hist:
            qv = np.array(self.qv_hist)
            if qv[:, 0].sum() > 0:
                self.v_eff = float((qv[:, 0] * qv[:, 1]).sum() / qv[:, 0].sum())
        self.f_release = float(
            np.interp(self.v_eff, [c["v_tilted"], c["v_vertical"]], [c["f_tilted"], c["f_vertical"]])
        )
        avail = c["volumes"] * liquid_ml - self.released
        dg = min(self.f_release * c["volumes"] * dv, max(avail, 0.0))
        self.released += dg
        self.bubbles += c["f_bubble"] * dg
        self.dv_in = dv
        return c["f_bubble"] * dg * 1e-6 * (c["gas_temperature_k"] / 273.15) / (1.0 - c["phi_liquid"])

    def report(self):
        return {"co2_released_ml": round(self.released, 2), "co2_bubbles_ml": round(self.bubbles, 2)}
