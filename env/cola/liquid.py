"""Upgrade a platform FluidObject to the cola's liquid recipe (`physics.cola.liquid` of its metadata): env.water.upgrade's
natural-spacing hex packing, mass from volume and density, and PhysX isosurface / anisotropy / smoothing, with the
cola's density, its isosurface budget (the foam's reserve tank and spilled drops need more subgrids) and its solver
iterations. Call it right after the FluidObject is created and before the simulation is reset; without it the asset
still loads through the platform alone, with the platform's defaults.
"""

from env.cola.recipe import recipe
from env.water import upgrade as water_upgrade


def upgrade(fluid, inst_config):
    """Returns env.water.upgrade's summary (count, volume, mass, particle volume, spacing, physics dt)."""
    liquid = recipe(inst_config)["liquid"]
    fluid.particle_system.CreateSolverPositionIterationCountAttr().Set(int(liquid["solver_iterations"]))
    return water_upgrade.upgrade(fluid, {"physics": {"water": liquid}})
