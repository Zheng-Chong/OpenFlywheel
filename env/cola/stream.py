"""Real-time cola pour rendering: env.water.stream with the cola's two looks, following the foam's resizing of the set.

The airborne stream (env.water.jet1d) is drawn with the stream material, the particles' isosurface (the cola in the cup
and in a see-through vessel, splashes) with the bulk material: the same OmniGlass absorption over a few millimetres,
so thin cola reads dark brown and a glassful near-black.

    r = ColaStreamRenderer(stage, fluid, vessel_path, vessel_bbox, receiver, stream_material, bulk_material, dt)
    each physics step i:  sim.step(...); r.step(i, draw=<this step is rendered>); foam.update(t, r.prev[0], r.probe)
    after a resize of the cola set by the foam:  r.resized(*foam.resize)
"""

import numpy as np
from pxr import UsdShade

from env.water.stream import StreamRenderer


class ColaStreamRenderer(StreamRenderer):
    def __init__(self, stage, fluid, vessel_path, vessel_bbox, receiver, stream_material, bulk_material, dt, **kw):
        kw.setdefault("root", "/World/cola_render")
        super().__init__(stage, fluid, vessel_path, vessel_bbox, receiver, stream_material, dt, **kw)
        bulk = UsdShade.Material(stage.GetPrimAtPath(bulk_material))
        UsdShade.MaterialBindingAPI.Apply(self.meshes["pool"].GetPrim()).Bind(bulk)
        self.stats["history_resets"] = 0

    @property
    def probe(self):
        """(exit point, exit velocity, flow rate) of the stream leaving the vessel, for env.cola.source."""
        return self.pos, (self.u0 if self.u0 is not None else np.zeros(3)), self.Q

    def _particles(self):
        P = super()._particles()
        if self.prev is not None and len(self.prev[0]) != len(P):  # a resize not taken over as written
            self.prev = None
            self.stats["history_resets"] += 1
        return P

    def resized(self, keep, added):
        """The cola set lost the particles ~keep and gained `added` (world, at rest): the history takes the new ids."""
        if self.prev is not None and len(self.prev[0]) == len(keep):
            P0, ins0 = self.prev
            self.prev = (np.vstack([P0[keep], added]), np.r_[ins0[keep], np.zeros(len(added), bool)])
        else:
            self.prev = None
