"""Pure-Python embodiment registries mapping robot_name -> robot_class and robot_config modules."""

from __future__ import annotations

ROBOT_CLASS_REGISTRY: dict[str, dict[str, object]] = {
    "franka": {
        "module": "franka",
        "classes": ("Franka",),
    },
    "x5": {
        "module": "x5",
        "classes": ("X5",),
    },
    "g1d": {  # unified tabletop + Flagship differential chassis (+ optional calibration: calibrated)
        "module": "g1d",
        "classes": ("G1DLeft", "G1DRight"),
    },
    "g1d_mobile": {  # backward-compatible alias of unified g1d
        "module": "g1d",
        "classes": ("G1DLeft", "G1DRight"),
    },
    "g1d_aurora_lite_ws": {
        "module": "g1d_aurora_lite_ws",
        "classes": ("G1DAuroraLeft", "G1DAuroraRight"),
    },
    "g1d_inspire_rh56dftp": {
        "module": "g1d_inspire",
        "classes": ("InspireLeft", "InspireRight"),
    },
}

ROBOT_CONFIG_REGISTRY: dict[str, str] = {
    "franka": "franka",
    "x5": "x5",
    "g1d": "g1d",
    "g1d_mobile": "g1d",
    "g1d_aurora_lite_ws": "g1d_aurora_lite_ws",
    "g1d_inspire_rh56dftp": "g1d_inspire_rh56dftp",
}

# Complete G1-D dexterous hand variants backed by _g1d_dexhands / g1d_dexhands.
DEXHAND_ROBOT_MODELS: tuple[str, ...] = (
    "g1d_wuji_hand2_1",
    "g1d_wuji_hand2_1_with_glove",
    "g1d_wuji_hand2_2",
    "g1d_wuji_hand2_2_with_glove",
    "g1d_sharpa_wave",
    "g1d_sharpa_wave_w01_se",
)

for _dex_model in DEXHAND_ROBOT_MODELS:
    ROBOT_CLASS_REGISTRY[_dex_model] = {"module": "g1d_dexhands", "classes": ("DexHandLeft", "DexHandRight")}
    ROBOT_CONFIG_REGISTRY[_dex_model] = _dex_model
