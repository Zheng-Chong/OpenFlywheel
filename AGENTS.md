# OpenFlywheel — Contributor & Agent Guide

This repository is **OpenFlywheel**, an open-source Real2Sim simulation, data generation, and policy evaluation codebase for academic research and teaching (built on RoboDojo + Isaac Sim / MuJoCo).

## Key Conventions

- **School lab scene**: `real2sim/scenes/real_scene4_school/` (`env_cfg/g1d_school.yml`) is the primary workspace scene.
- **Upstream compatibility paths**: `task/RoboDojo/`, `Assets/Object/RoboDojo/`, and `Assets/Eval_Layout/RoboDojo/` are preserved for compatibility with upstream RoboDojo layouts and tasks.
- **Data contract**: G1-D trajectories follow `scripts/datagen/CONTRACT.md` (30 Hz; 16-dim `[L7, LG, R7, RG]`, 19-dim fixed-base wholebody `g1d_wb19`, 57-dim Wuji Hand 2.1/2.2 wholebody with optional knit glove skinning, and 61-dim Sharpa Wave / W01 SE wholebody; ChArUco-calibrated Dex1-1 wrist cameras; optional depth, camera intrinsics/extrinsics, 2D affordance, and `--annotate` target box/grasp recording).
- **Object affordance, embodiments & adapters**: Offline geometric/VLM/dexterous affordance annotation and public asset adapters live in `scripts/objects/` (`affordance*.py`, `dexhand_spec.py`, `sculta_to_usd.py`) with online planners in `scripts/g1d/affordance_*.py` and single-hand URDF auto-assembly in `scripts/embodiments/`.
- **Environment variables**: Public runtime toggles use the `OFW_*` prefix (e.g. `OFW_COLLECT_DEPTH`, `OFW_COLLECT_AFFORDANCE`, `OFW_ROBOT_OVERLAY`, `OFW_EXPERT_MODE`, `OFW_G1D_SYSID`, `OFW_NO_VIDEO`).
- **Simulation backends**: Default is `isaacsim` (Isaac Sim 5.1 + PhysX); CPU `mujoco` backend is available for rigid-body debugging (`env/backends/README.md`).

## Verification

Before committing changes, run the CPU checks:

```bash
bash scripts/check.sh
```
