"""Upgrade a platform FluidObject (env/scene_manager/objects/fluid.py) to the water recipe in its metadata's
`physics.water` block: particles hexagonally packed at the PBD fluid's natural spacing (about 1.8 fluid rest offsets;
the platform's cubic grid at 2 rest offsets settles into a smaller volume), the set's mass from the water's volume and
density, and the PhysX isosurface / anisotropy / smoothing parameters (the platform applies these APIs with their
defaults). Call it right after the FluidObject is created and before the simulation is reset. Without it the asset
still loads through the platform alone, with the platform's defaults.
"""

import math

import numpy as np
from pxr import PhysxSchema, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull


def hex_points_in_hull(vertices, spacing, margin):
    """Hexagonal close packing at `spacing` inside the convex hull of `vertices`, at least `margin` off its faces."""
    hull = ConvexHull(vertices)
    lo, hi = vertices.min(0), vertices.max(0)
    dz, dy = spacing * math.sqrt(2 / 3), spacing * math.sqrt(3) / 2
    layers = []
    for layer, z in enumerate(np.arange(lo[2], hi[2] + 1e-9, dz)):
        for row, y in enumerate(np.arange(lo[1], hi[1] + 1e-9, dy)):
            off = spacing / 2 * ((row + layer) % 2) + (spacing * math.sqrt(3) / 6 if layer % 2 else 0.0)
            xs = np.arange(lo[0] + off, hi[0] + 1e-9, spacing)
            layers.append(np.column_stack([xs, np.full(len(xs), y), np.full(len(xs), z)]))
    P = np.vstack(layers)
    eq = hull.equations  # n . x + d <= 0 inside, n unit
    inside = (P @ eq[:, :3].T + eq[:, 3]).max(1) <= -margin
    return P[inside], float(hull.volume)


def upgrade(fluid, inst_config):
    """Apply `physics.water` of inst_config to fluid (a FluidObject). Returns a summary, or None without the block."""
    w = inst_config.get("physics", {}).get("water")
    if not w:
        return None
    stage = fluid.stage
    ps = fluid.particle_system.GetPrim()
    iso_cfg, ani_cfg, sm_cfg = w.get("isosurface", {}), w.get("anisotropy", {}), w.get("smoothing", {})
    if iso_cfg:
        iso = PhysxSchema.PhysxParticleIsosurfaceAPI.Apply(ps)
        iso.CreateIsosurfaceEnabledAttr(True)
        iso.CreateMaxVerticesAttr(iso_cfg.get("max_vertices", 1024 * 1024))
        iso.CreateMaxTrianglesAttr(iso_cfg.get("max_triangles", 2 * 1024 * 1024))
        iso.CreateMaxSubgridsAttr(iso_cfg.get("max_subgrids", 4 * 1024))
        iso.CreateGridSpacingAttr(iso_cfg["grid_spacing"])
        iso.CreateSurfaceDistanceAttr(iso_cfg["surface_distance"])
        iso.CreateGridFilteringPassesAttr(iso_cfg.get("filtering_passes", "GSRS"))
        iso.CreateGridSmoothingRadiusAttr(iso_cfg["smoothing_radius"])
        iso.CreateNumMeshSmoothingPassesAttr(iso_cfg.get("mesh_smoothing_passes", 1))
        iso.CreateNumMeshNormalSmoothingPassesAttr(iso_cfg.get("normal_smoothing_passes", 2))
    if ani_cfg:
        ani = PhysxSchema.PhysxParticleAnisotropyAPI.Apply(ps)
        ani.CreateParticleAnisotropyEnabledAttr(True)
        ani.CreateScaleAttr(ani_cfg.get("scale", 5.0))
        ani.CreateMinAttr(ani_cfg.get("min", 1.0))
        ani.CreateMaxAttr(ani_cfg.get("max", 2.0))
    if sm_cfg:
        sm = PhysxSchema.PhysxParticleSmoothingAPI.Apply(ps)
        sm.CreateParticleSmoothingEnabledAttr(True)
        sm.CreateStrengthAttr(sm_cfg.get("strength", 0.3))

    # repack the water's volume (the platform deactivated the volume mesh after sampling it)
    mesh_prim = stage.GetPrimAtPath(fluid.mesh_prim_path)
    mesh_prim.SetActive(True)
    cloud = np.array(UsdGeom.Mesh(stage.GetPrimAtPath(fluid.mesh_prim_path)).GetPointsAttr().Get(), float)
    stage.GetPrimAtPath(fluid.mesh_prim_path).SetActive(False)
    cloud = cloud * np.asarray(fluid.visual_scale, float)
    spacing = float(w["spacing"])
    P, volume = hex_points_in_hull(cloud, spacing, margin=0.5 * spacing)
    density = float(w.get("density", 1000.0))
    inst = fluid.point_instancer
    inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    inst.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(np.zeros_like(P, np.float32)))
    inst.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.zeros(len(P), np.int32)))
    UsdPhysics.MassAPI.Apply(inst.GetPrim()).CreateMassAttr().Set(density * volume)
    fluid.init_particle_positions = [tuple(p) for p in P.astype(float)]
    fluid.init_particle_velocities = [(0.0, 0.0, 0.0)] * len(P)
    return {
        "count": int(len(P)),
        "volume_m3": volume,
        "mass_kg": density * volume,
        "particle_volume_m3": volume / max(len(P), 1),
        "spacing_m": spacing,
        "physics_dt_s": w.get("physics_dt"),
    }
