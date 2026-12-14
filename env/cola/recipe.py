"""The approved cola recipe: the PBD cola, its look and the foam model with their calibrated amounts and sources.

scripts/objects/make_cola_asset.py writes RECIPE into the asset's metadata (`physics.cola`); env.cola reads it from
there (recipe(inst_config)) and falls back to these values for anything the metadata leaves out. Lengths in m, times in
s, colours linear RGB.
"""

import copy

FRO = 0.001 / 1.8  # fluid rest offset of the 1.0 mm cola particles

RECIPE = {
    "liquid": {
        "density": 1040.0,
        "spacing": 0.001,
        "packing": "hex",
        "physics_dt": 0.0005,
        "solver_iterations": 16,
        "isosurface": {
            "grid_spacing": round(1.5 * FRO, 7),
            "surface_distance": round(2.5 * FRO, 7),
            "smoothing_radius": round(1.5 * FRO, 7),
            "filtering_passes": "GSRS",
            "mesh_smoothing_passes": 1,
            "normal_smoothing_passes": 2,
            "max_subgrids": 16384,
        },
        "anisotropy": {"scale": 5.0, "min": 1.0, "max": 2.0},
        "smoothing": {"strength": 0.3},
    },
    # OmniGlass: thin stream dark brown, thick cola (cup, bottle) near-black; opaque white foam
    "look": {
        "stream": {
            "mdl": "Material/Fluid/Cola_Stream.mdl",
            "glass_color": [0.20, 0.06, 0.02],
            "depth": 0.003,
            "ior": 1.34,
        },
        "bulk": {"mdl": "Material/Fluid/Cola_Bulk.mdl", "glass_color": [0.12, 0.03, 0.01], "depth": 0.002, "ior": 1.34},
        "foam": {"mdl": "Material/Fluid/Cola_Foam.mdl", "color": [1.0, 1.0, 0.98], "roughness": 0.6, "emissive": 0.3},
        "bubbles": {"opacity": 0.35, "width": 0.0006},
    },
    "foam": {
        "spacing": 0.003,
        "density": 100.0,
        "solver_iterations": 16,
        "max_velocity": 2.0,
        "material": {
            "viscosity": 1000.0,
            "cohesion": 5.0,
            "surface_tension": 2.0,
            "friction": 0.8,
            "adhesion": 0.0,
            "adhesion_offset_scale": 1.0,
            "damping": 1.0,
            "gravity_scale": 1.0,
        },
        "reserve": 20000,
        "update_every": 20,
        "birth_spread": 0.005,
        "cell_cap": 2,
        "spawn_cap": 400,
        "seed": 0,
        # multiples of the foam's fluid rest offset (spacing / 1.8); surface 1.0 keeps it 1 mm clear of the glass
        "isosurface": {
            "grid": 1.0,
            "surface": 1.0,
            "smoothing": 1.5,
            "mesh_smoothing_passes": 2,
            "normal_smoothing_passes": 2,
            "max_subgrids": 2048,
            "double_sided": True,
        },
    },  # fmt: skip
    "co2": {
        "volumes": 3.75,
        "f_tilted": 0.18,
        "f_vertical": 0.29,
        "v_tilted": 0.5,
        "v_vertical": 1.5,
        "arrival_smooth": 5,
        "vimp_window": 20,
        "f_bubble": 0.9,
        "phi_liquid": 0.25,
        "v_rise": 0.2,
        "gas_temperature_k": 293.15,
    },
    "diffuse": {"threshold": 0.1, "lifetime": 0.5, "max_multiplier": 0.05},
    "decay": {"tau": 4.0, "order": "top"},
    "drainage": {"tau": 2.0, "phi_dry": 0.045, "cell": 0.006, "group": 8},
    "support": {
        "pitch": 0.010,
        "ring_r": 0.0045,
        "hex_k": 1.2,
        "ring_chord": 1.0,
        "clear": 0.0005,
        "length": 0.030,
        "gap": 0.0005,
        "smooth": 0.3,
        "alpha": 0.6,
        "vmax": 0.3,
        "fall_vz": 0.35,
        "topk_depth": 0.001,
    },
}

SOURCES = [
    {"quantity": "dissolved CO2", "value": "3.75 volumes (7.35 g/L)", "range": "3.5-3.8 volumes (Coca-Cola, Pepsi)",
     "source": "Coca-Cola European Product Information Sheet (NHS Supply Chain AAR157 / AAR426): carbonation 3.75 "
               "volumes; Power Brands, Carbonation facts; Taste Lab, Carbonation rate by style (1 volume = 1.96 g/L)"},
    {"quantity": "CO2 released by a tilted pour", "value": "0.18 at impact speed <= 0.5 m/s",
     "range": "14 % (4 C) to 32 % (18 C)", "source": "Liger-Belair et al., On the losses of dissolved CO2 during "
                                                     "champagne serving, J. Agric. Food Chem. 58 (2010) 8768"},
    {"quantity": "CO2 released by a vertical pour", "value": "0.29 at impact speed >= 1.5 m/s",
     "range": "26 % (4 C) to 35 % (18 C)", "source": "Liger-Belair et al. 2010 (as above)"},
    {"quantity": "impact speeds of the two pours", "value": "0.5 and 1.5 m/s, linear in between",
     "range": "-", "source": "our assumption (stream sliding down the wall vs free-falling stream)"},
    {"quantity": "share of the released CO2 leaving as bubbles", "value": "0.9", "range": "-",
     "source": "our surface-renewal estimate: diffusion through the free surfaces carries ~10 % during a pour"},
    {"quantity": "liquid fraction of fresh foam", "value": "0.25", "range": "round bubbles down to ~0.36, drains to ~0.05",
     "source": "Multivariate analyses of beer foam stand, J. Inst. Brew. 112 (2006); Dynamic changes in dispensed beer "
               "foam, J. Inst. Brew. 99 (1993); Teclis FOAMSCOPE Coca-Cola Zero"},
    {"quantity": "foam lifetime", "value": "e-folding 4 s, decayed from the top",
     "range": "2.6 s to 17 s", "source": "NC State, To foam or not to foam, SESUG 2014 (80 Coca-Cola products, median "
                                         "dissolve time 12 s); Teclis FOAMSCOPE Coca-Cola Zero (decay over 2-12 s)"},
    {"quantity": "bubble rise speed", "value": "0.2 m/s", "range": "0.13-0.30 m/s at 0.6 mm radius",
     "source": "Manica et al., Adv. Colloid Interface Sci. 235 (2016) 214"},
    {"quantity": "drainage time", "value": "e-folding 2 s", "range": "liquid fraction 15.8 % to ~2-3 % within ~3 s",
     "source": "Teclis Scientific, FOAMSCOPE - Coca-Cola Zero foam analysis, application note; scaling check: "
               "A. Saint-Jalmes, Soft Matter 2 (2006) 836"},
    {"quantity": "dry-foam liquid fraction", "value": "0.045", "range": "plateau 3-7 %",
     "source": "Teclis FOAMSCOPE Coca-Cola Zero (as above)"},
    {"quantity": "foam adhesion to glass", "value": "0", "range": "-",
     "source": "cola foam laces glass far less than beer foam; PBD adhesion is an on/off stick (any value > 0 left "
               "foam frozen on the wall)"},
    {"quantity": "cola density", "value": "1040 kg/m3", "range": "1.03-1.05 g/ml for sugared colas",
     "source": "regular Coca-Cola, ~10.6 g sugar per 100 ml"},
]  # fmt: skip


def merge(base, over):
    """base updated recursively with over (dicts merged key by key, everything else replaced)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def recipe(inst_config=None):
    """The asset's `physics.cola` block over RECIPE."""
    return merge(RECIPE, ((inst_config or {}).get("physics") or {}).get("cola"))
