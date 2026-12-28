# OpenFlywheel

**OpenFlywheel** is an open-source Real2Sim robot simulation, scripted data generation, and policy evaluation framework built for academic research and teaching.

Built on top of [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) and NVIDIA Isaac Sim (with optional Genesis, IsaacLab Newton, and CPU MuJoCo backends), OpenFlywheel provides:

- **Unitree G1-D** bimanual manipulation setup (`env_cfg/g1d_school.yml`, `env_cfg/g1d_wb.yml`) with ChArUco-calibrated Dex1-1 wrist cameras, Mid-360 head LiDAR (`env/lidar_manager/`), sysid-calibrated waist/lift/chassis dynamics, parallel grippers (16-DoF tabletop & 19-DoF fixed-base wholebody), and optional dexterous hand embodiments (61-DoF Sharpa Wave & matte-black W01 SE, 57-DoF Wuji Hand 2.1/2.2 including real-time knit `_with_glove` variants, and Inspire RH56DFTP), plus single-hand URDF auto-assembly (`scripts/embodiments/`).
- **Multi-Backend & Native C++17 Acceleration** (`env/backends/`, `env/assets/`, `src/ofw_native/`): unified simulation backend protocol across Isaac Sim, Genesis, IsaacLab Newton, and MuJoCo, lazy USD-to-URDF/MJCF compilation, and optional C++17 zero-GIL FK/DLS-IK/BVH-SDF and multi-threaded hashing extensions (`scripts/build_native.sh`).
- **School Laboratory & Procedural Studio Scenes** (`real2sim/scenes/real_scene4_school/`, `blocks_studio{,_alt}/`): calibrated tabletop workspaces plus 3DGS tomography and BVH collider audit tools (`scripts/scenes/`).
- **Object Affordance, Fluid/Cloth Assets & Asset QA** (`scripts/objects/`, `env/water/`, `env/cola/`): automated Stage 1–3 multi-hand affordance annotation (`affordance*.py`, `dexhand_spec.py`), Isaac Sim physical grasp verification, 6-rule asset library audit & UV-safe mesh optimization (`audit_asset_library.py`, `optimize_assets.py`), Sculta-Pipe B-Rep-to-USD conversion, experimental pourable water/cola and GPU cloth towel folding/wiping tasks, and adapters for public datasets (RoboCasa, SimReady, GSO, Poly Haven, MolmoSpaces THOR/Objaverse, Palatial, USDCraft-10K, ProjectSim, ArtVIP, PartNet-Mobility, FMB).
- **Scripted Data Generation & Evaluation**: reproducible layout generation, human-limit-enforced closed-loop & affordance-guided experts (`scripts/g1d/`, `scripts/dexhands/`), dexterous-hand policy gating (`dexhand_policy.py`), default lossless 16-bit FFV1 depth video & 2D affordance recording (`scripts/datagen/{collect,depth_video,export}.py`), offline imaging quality scanning (`imaging_quality.py`), multi-embodiment twitch filtering (`twitch.py`), dynamic layout pooling, HDF5/LeRobot v3 export, and closed-loop policy evaluation (`src/eval_client/`, `scripts/g1d/serve_ewam_g1d_dex61.py`).

---

## Repository Structure

```text
OpenFlywheel/
├── env/                   # Simulation environment & backends (Isaac Sim / MuJoCo)
├── env_cfg/               # Robot, camera, sim, and scene configs (e.g. g1d_school.yml)
├── real2sim/
│   ├── scenes/
│   │   └── real_scene4_school/   # School lab green-screen tabletop scene
│   ├── objects/                  # Curated Rigid, Clutter, and Garment objects
│   ├── robot/                    # G1-D robot & end-effector descriptions
│   ├── grippers/                 # Gripper assets & specs
│   ├── embodiments/              # Embodiment metadata
│   └── tasks/                    # Task specs & benchmarks
├── task/RoboDojo/         # Task implementations & reward definitions
├── src/
│   ├── eval_client/       # Policy evaluation client & server interface
│   ├── ofw_native/        # Optional C++17 zero-GIL FK/IK/BVH & hashing extensions
│   └── real2sim_deformables/     # Deformable object runtime helpers
├── scripts/
│   ├── datagen/           # Scripted expert collection, replay, and LeRobot export
│   ├── g1d/               # G1-D asset builder, scripted demos, and task utilities
│   ├── objects/           # Object asset adapters (blocks, cups, articulated, etc.)
│   ├── scenes/            # Scene building, camera overlay, and appearance tools
│   └── check.sh           # CPU unit tests & lint checks
├── tests/                 # Physics & contact unit tests
└── utils/                 # Shared utilities
```

---

## Quick Start

### 1. Environment Setup

Install NVIDIA Isaac Sim 5.1+ (or use the CPU MuJoCo backend for rigid-body debugging) and Python 3.11+:

```bash
pip install -r scripts/requirements.txt
# Optional: CPU MuJoCo backend
pip install -r scripts/requirements-mujoco.txt
```

Initialize submodules if you need `XPolicyLab` / `IsaacLab` / `curobo`:

```bash
git submodule update --init --recursive
```

### 2. School Lab Scene & G1-D Config

The default school lab environment configuration is [`env_cfg/g1d_school.yml`](env_cfg/g1d_school.yml) backed by [`real2sim/scenes/real_scene4_school/`](real2sim/scenes/real_scene4_school/).

- Robot: Unitree G1-D with Dex1-1 grippers (16-DoF action space: `[L7, LG, R7, RG]` at 30 Hz).
- Cameras: `cam_head`, `cam_left_wrist`, `cam_right_wrist`.
- Data contract: see [`scripts/datagen/CONTRACT.md`](scripts/datagen/CONTRACT.md).

### 3. Running CPU Checks

```bash
bash scripts/check.sh
```

### 4. Scripted Data Generation & Evaluation

See [`scripts/datagen/SKILL.md`](scripts/datagen/SKILL.md) and [`scripts/datagen/CONTRACT.md`](scripts/datagen/CONTRACT.md) for layout generation, scripted expert collection (`scripts/datagen/collect.py`), batch runs (`scripts/datagen/run_batch.py`), and LeRobot v3 export (`scripts/datagen/export.py`).

---

## Included Objects

`real2sim/objects/` includes a clean set of basic manipulation objects for lab experiments:

- **Rigid**: `basket`, `ceramic_cup`, `measuring_cup`, `plastic_box`, `plastic_cup`, `plastic_mug`, `red_bean`, `soda_can`, `wave_curve_cup`, `wooden_arch_block`
- **Clutter**: `metal_cup`, `paper_cup`, `plastic_bottle`
- **Garment**: `microfiber_towel`
- **Fluid & Dynamic (experimental)**: `water`, `cola`, `shoelace`

---

## Changelog & Releases

See [CHANGELOG.md](CHANGELOG.md) and [GitHub Releases](https://github.com/Zheng-Chong/OpenFlywheel/releases) for version history and release notes.

---

## License & Acknowledgements

OpenFlywheel is released under the [MIT License](LICENSE).
Upstream simulation architecture and benchmark compatibility paths (`task/RoboDojo/`, `Assets/Object/RoboDojo/`, `Assets/Eval_Layout/RoboDojo/`) originate from [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo).
Third-party object libraries (e.g., RoboCasa, ArtVIP, PartNet-Mobility, FMB, Sand3D) remain subject to their respective upstream licenses.
