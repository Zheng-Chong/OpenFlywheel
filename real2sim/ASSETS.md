# OpenFlywheel Assets Guide

This document summarizes the open-source robot embodiments, scenes, curated manipulation objects, and public dataset adapters included in **OpenFlywheel**.

## Robot Embodiments

| Embodiment | Action Dim | URDF & Assets | Env Config |
| :-- | :--: | :-- | :-- |
| Unitree G1-D + Dex1-1 (tabletop) | 16D (`[L7, LG, R7, RG]`) | `real2sim/robot/g1d_v4/` | `env_cfg/g1d_school.yml` |
| Unitree G1-D + Dex1-1 (fixed-base wholebody) | 19D (`+ waist/lift`) | `real2sim/robot/g1d_v4/` | `env_cfg/g1d_wb.yml`, `env_cfg/g1d_beans_rigid_wb.yml` |
| Unitree G1-D + Sharpa Wave | 61D wholebody | `real2sim/robot/g1d_sharpa_wave/` | `env_cfg/g1d_sharpa_wave.yml`, `env_cfg/g1d_sharpa_x_anything_wb.yml` |
| Unitree G1-D + Sharpa Wave W01 SE | 61D wholebody | `real2sim/robot/g1d_sharpa_wave_w01_se/` | `env_cfg/g1d_sharpa_wave_w01_se.yml` |
| Unitree G1-D + Wuji Hand 2.1 / 2.2 (bare & `_with_glove`) | 57D wholebody | `real2sim/robot/g1d_wuji_hand2_{1,2}{,_with_glove}/` | `env_cfg/g1d_wuji_hand2_{1,2}{,_with_glove}.yml` |
| Unitree G1-D + Inspire RH56DFTP | 26D / 29D | `real2sim/robot/g1d_inspire_rh56dftp/` | `env_cfg/g1d_inspire_rh56dftp.yml` |
| Unitree G1-D + Aurora Lite WS | 16D | `real2sim/robot/g1d_aurora_lite_ws/` | `env_cfg/g1d_aurora_lite_ws.yml` |

## Scenes

| Scene | Directory | Env Config | Notes |
| :-- | :-- | :-- | :-- |
| School Laboratory (`real_scene4`) | `real2sim/scenes/real_scene4_school/` | `env_cfg/g1d_school.yml` | Calibrated green-screen tabletop workspace |
| Blocks Studio | `real2sim/scenes/blocks_studio/` | `env_cfg/g1d_blocks_studio.yml`, `env_cfg/g1d_blocks_studio_wuji_hand2_1_with_glove.yml` | Procedural studio tabletop for 5D×4L block benchmarks |
| Blocks Studio Alt | `real2sim/scenes/blocks_studio_alt/` | `env_cfg/g1d_blocks_studio_alt.yml`, `env_cfg/g1d_blocks_studio_alt_wuji_hand2_1_with_glove.yml` | Alternate studio lighting/surface variant |

## Curated Manipulation Objects (`real2sim/objects/`)

- **Rigid**: `basket`, `ceramic_cup`, `measuring_cup`, `plastic_box`, `plastic_cup`, `plastic_mug`, `red_bean`, `soda_can`, `wave_curve_cup`, `wooden_arch_block`
- **Clutter**: `metal_cup`, `paper_cup`, `plastic_bottle`
- **Garment**: `microfiber_towel`
- **Fluid (experimental)**: `water` (`env/water/`), `cola` (`env/cola/`)
- **Dynamic (experimental)**: `shoelace` (`real2sim/objects/Dynamic/shoelace/00001/`)

## Public Object Library Adapters (`scripts/objects/`)

OpenFlywheel provides scripts and unit tests to convert and validate third-party public object datasets (subject to their respective upstream licenses):

- **Rigid & Commercial Pools**: SimReady (`simready.py`), Poly Haven CC0 (`polyhaven_models.py`), MolmoSpaces THOR & Objaverse (`molmospaces_thor.py`, `molmospaces_objaverse.py`), Palatial (`palatial.py`), USDCraft-10K (`usdcraft.py`), ProjectSim (`projectsim.py`), GSO (`gso.py`), FMB (`fmb.py`), ManiTwin (`manitwin.py`), GenieSim (`geniesim.py`), Video2Data (`video2data.py`).
- **Articulated Objects**: RoboCasa (`robocasa.py`), ArtVIP (`artvip.py`), PartNet-Mobility (`partnet_mobility.py`), unified adapter (`articulated.py`).
- **B-Rep / Parametric Modeling**: Sculta-Pipe to USD converter (`sculta_to_usd.py`, `sculta_recipes/`).
- **Affordance Annotation**: Geometric Stage 1, Isaac Sim Stage 2, and VLM Stage 3 pipelines (`affordance.py`, `affordance_vlm.py`, `affordance_dexhand.py`, `affordance_wuji.py`, `affordance_2d.py`).
