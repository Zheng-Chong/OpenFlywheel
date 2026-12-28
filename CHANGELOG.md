# Changelog

All notable changes to **OpenFlywheel** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), using calendar release tags (`vYYYY.MM.DD`).

## [v2026.12.29] - 2026-12-29

### Added
- **Unified Multi-Backend Simulation Layer & Asset Compiler**:
  - Added backend protocol, capability contracts, and registry (`env/backends/{protocol,contracts,registry,_common}.py`, `env/sim_backend.py`) with a new Genesis backend (`env/backends/genesis/`), Isaac Sim adapters (`env/backends/isaacsim/`), and expanded IsaacLab Newton & MuJoCo backends, plus a multi-backend benchmark runner (`scripts/benchmarks/backend_compare.py`, `scripts/prototypes/genesis_5090_spike.py`).
  - Added lazy content-addressed backend asset compiler & multi-format resolver (`env/assets/{manifest,resolver,compiler}.py`) and backend-neutral robot spec contracts covering all 11 G1-D embodiments (`env/robot_manager/robot_config/{specs,dexhand_spec,_g1d_bake}.py`).
- **Zero-GIL C++17 Native Acceleration (`src/ofw_native/`)**:
  - Added `scripts/build_native.sh` and C++17 native modules (`src/ofw_native/_ofw_kin_geom.cpp`, `src/ofw_native/ofw_hash.cpp`) providing zero-GIL URDF FK, batched DLS-IK, BVH-SDF triangle distance queries, and multi-threaded SHA-256 / JPEG validation / mirror hardlink tooling (`tests/test_ofw_native.py`).
- **Human Physiological Joint Limits, Whole-Body Dexterous Framework & New Manipulation Tasks**:
  - Added anatomical joint limits and torso-clearance projection (`scripts/dexhands/{human_limits,humanlike_motion,sharpa_table_clearance}.py`), standardized whole-body/fingertip IK & expert framework (`scripts/dexhands/{wholebody_ik,fingertip_ik,wb_control,arm_kin,expert_framework,expert_template}.py`), and G1-D trim meshes across all 8 robot URDFs (`real2sim/robot/*/meshes/g1d_trim/`).
  - Added Sharpa Wave block manipulation plugins (13 tasks), mobile whole-body block/pour-beans layouts (`scripts/datagen/{blocks_mobile_layouts,pour_beans_mobile_layouts}.py`), beverage row pick/place, pyramid bottle pick, water cup pouring/placing, and GPU cloth towel folding & table wiping (`task/RoboDojo/tasks/g1d_{fold_towel,wipe_table_towel,pick_beverage_row,place_beverage,pick_pyramid_bottle,place_water_cup,pour_water_bottle_cup}.py`, `env/scene_manager/objects/garment_grasp.py`).
  - Added 19-DoF fixed-base wholebody pour-beans expert (`scripts/datagen/plugins/g1d_pour_beans_plus_wholebody.py`) and side-by-side target decoy recipes (`scripts/datagen/recipes/`).
- **Lossless 16-bit FFV1 Depth Video, Head LiDAR & Stereo 61-D Policy Eval**:
  - Upgraded raw HDF5 and LeRobot v3 depth recording/export to lossless 16-bit `ffv1` (`gray16le`, `.mkv`) with default depth capture enabled across camera/env configs (`scripts/datagen/{depth_video,_lerobot_exporter}.py`).
  - Added Livox Mid-360 head LiDAR simulation (`env/lidar_manager/lidar_manager.py`, `env_cfg/lidar/`, `scripts/g1d/check_head_lidar.py`) and tactile map runtime (`env/observation_manager/tacmap_runtime.py`).
  - Added 61-D head-stereo WebSocket policy server/client (`scripts/g1d/{serve_ewam_g1d_dex61,remote_policy_dex61}.py`).
- **Asset Quality Gate, Mesh Optimization & Beverage Asset Builders**:
  - Added unified 6-rule asset quality auditor (`scripts/objects/audit_asset_library.py`), UV-safe mesh/texture optimizer (`optimize_assets.py`), blindspot/caption/material/deformable repair tools (`fix_blindspot_defects.py`, `fix_captions_audit.py`, `fix_objaverse_materials.py`, `repair_usdcraft_daily_deformable.py`), package layering (`pkg_layering.py`), and beverage bottle/can builders (`make_{fanta_can,genki_bottle,nongfu_green_bottle,capped_full_plastic_bottle,rigid_plastic_bottle}.py`, `sketchfab_soda_cans.py`).

### Changed
- Refactored `env/environment/` (`sim_config.py`, `task_lifecycle.py`) and `env/reward_manager/` (`_geometry_ops.py`, `_spatial_predicates.py`, `_task_predicates.py`) for cleaner modularity and hot-loop performance.
- Added symbol-scoped expert release fingerprinting (`scripts/datagen/experts.py`), paired A/B comparison (`paired_ab_compare.py`), and G1-D robot appearance baking (`scripts/g1d/bake_robot_appearance.py`).
- Upgraded `scripts/embodiments/` with wrist close-up verification renders (`render_wrist_closeups.py`) and frame-mass queries.

## [v2026.12.14] - 2026-12-14

### Added
- **Sharpa Wave W01 SE Embodiment & Wrist Adapter Flange**:
  - Added matte-black `g1d_sharpa_wave_w01_se` embodiment with dorsal shells, machined silver joints, LED accents, and G1-D adapter flange (`env/robot_manager/robot_config/g1d_sharpa_wave_w01_se.py`, `env_cfg/g1d_sharpa_wave_w01_se.yml`, `real2sim/{robot,embodiments}/g1d_sharpa_wave_w01_se/`).
- **Wuji Hand Knit Glove Skinning, Bridge Flange & Blocks Experts**:
  - Added real-time continuous knit glove skinning (`env/robot_manager/robot_config/_wuji_knit_glove.py`, `scripts/dexhands/bake_glove_skin.py`) and 13 mm STEP bridge flange (`scripts/dexhands/bridge_flange.py`).
  - Added Wuji Hand 2.1 `_with_glove` block manipulation experts and 10 task plugins (`scripts/dexhands/blocks_wuji.py`, `scripts/datagen/plugins/g1d_*_wuji_hand2_1.py`, `env_cfg/g1d_blocks_studio*_wuji_hand2_1_with_glove.yml`), plus Phase 0 manipulation skill primitives (`scripts/g1d/{wuji_primitives,wuji_skill_vocab}.py`, `scripts/dexhands/x_anything_wuji_p0.py`).
- **Closed-Loop Multi-Hand Infrastructure & Policy Gate**:
  - Added unified `DexHandSpec` / `hand_registry` multi-hand abstraction (`scripts/objects/dexhand_spec.py`, `scripts/dexhands/hand_registry.py`), closed-loop primitives, unified tactile bridge, spatial constraints, kinematics preview, per-stage funnel attribution, and dexterous-hand expert policy gating (`scripts/datagen/{dexhand_policy,stage_attribution}.py`).
- **G1-D System-ID Dynamics, Command IK & SuperMimic Plant**:
  - Added Unitree SDK/sysid-calibrated G1-D waist, lift, and chassis dynamics (`env/robot_manager/robot_class/g1d_sysid.py`), command-IK and trajectory smoothing (`scripts/g1d/{command_ik,smooth}.py`), and SuperMimic plant server (`scripts/g1d/supermimic_plant.py`).
- **Single-Hand URDF Auto-Assembly & Versioned Embodiment Store**:
  - Added single-hand XZ-mirroring URDF/mesh assembler, CAS-deduplicated local revision store, and `OFW_ROBOT_OVERLAY` runtime loader (`scripts/embodiments/{assembler,store}.py`, `env/robot_manager/runtime_embodiment.py`).
- **Pourable Fluid/Dynamic Experimental Assets & Sculta B-Rep Bridge**:
  - Added experimental pourable water & cola/foam physics (`env/water/`, `env/cola/`, `real2sim/objects/Fluid/{water,cola}/`), dynamic shoelace bowknot (`real2sim/objects/Dynamic/shoelace/00001/`), and Sculta-Pipe B-Rep-to-USD converter (`scripts/objects/sculta_to_usd.py`).
- **Offline Imaging QA, 3DGS Scene Audits & Demo Cameras**:
  - Added offline camera imaging quality scanner (`scripts/datagen/imaging_quality.py`), 3DGS/PLY tomography and BVH collider audit tools (`scripts/scenes/{reconstruct_3dgs,ply_tomography,bvh_audit}.py`), and multi-view episode demo cameras (`src/eval_client/demo_camera.py`).

### Changed
- Refactored `env/robot_manager/` with pure embodiment registry (`registry.py`), shared helpers (`_g1d_common.py`, `_base.py`), and writable temporary `usd_dir` fallback for read-only asset mounts.
- Upgraded Sharpa Wave pour-beans expert (v19–v23: FK-calibrated thumb wrap, C-shaped pre-grasp cradle, rim clearance) and Wuji Hand 2.1 X-Anything handover/carry experts (`x_anything_wuji.py`, 839-object verified pool).
- Enforced `CONTAINER_MIN_MASS=0.25kg` on rigid-bean containers (`env/scene_manager/objects/rigid.py`), switched commercial pools from untextured Sand3D to textured SimReady, added multi-embodiment arm slicing in `twitch.py`, and updated `src/eval_client/` with chunk-boundary rendering and persistent worker support.
- Standardized public `OFW_*` environment variables, added CI concurrency/pip caching (`.github/workflows/checks.yml`), and expanded `scripts/check.sh`.

## [v2026.12.03] - 2026-12-03

### Added
- **ChArUco-Calibrated G1-D Dex1-1 Wrist Camera Alignment**:
  - Aligned default Dex1-1 wrist camera extrinsics (`pos: [0.0715, 0, 0.0448]`, 30° pitch down) in `scripts/g1d/{left,right}_robot_config.yml` and working-range autofocus intrinsics (`fx ≈ 298 px`, `horizontal_aperture: 21.477`, `vertical_aperture: 16.107`) in `env_cfg/camera/template.py` to ChArUco-calibrated real G1-D hardware.
- **Independent Wuji Hand 2.1 / 2.2 `_with_glove` Embodiments & 57D Wholebody X-Anything Pipeline**:
  - Added `g1d_wuji_hand2_1_with_glove` and `g1d_wuji_hand2_2_with_glove` robot configs, URDFs, meshes, and embodiment metadata (`env/robot_manager/robot_config/g1d_wuji_hand2_{1,2}_with_glove.py`, `env_cfg/g1d_wuji_hand2_{1,2}_with_glove.yml`, `real2sim/{robot,embodiments}/g1d_wuji_hand2_{1,2}_with_glove/`).
  - Added Wuji Hand 2.1 (57-DoF wholebody) Route A affordance annotation, online planner, and X-Anything experts/plugins (`scripts/objects/affordance_wuji.py`, `scripts/g1d/affordance_wuji.py`, `scripts/dexhands/x_anything_wuji.py`, `scripts/datagen/plugins/g1d_*_wuji_hand2_1.py`).
  - Extended `ObsManager._measured_grippers` to return measured finger joint positions for dexterous hands, and added Wuji hand affordance detection in `env/observation_manager/vision_utils.py`.
- **Per-Frame Target BBox / Hindsight Grasp Annotation & Pour-Beans Atomic Phases**:
  - Added `scripts/datagen/annotate.py` (`collect.py --annotate` / `run_batch.py --annotate`) for per-frame 2D target bounding boxes, visibility shares, hindsight grasp points, and overlay rendering.
  - Added per-frame atomic pour-beans phase labeling (`scripts/datagen/pour_phases.py`, `scripts/g1d/cup_to_cup_phases.py`).
- **G1-D Blocks 5D×4L Tasks & Procedural Studio Scenes**:
  - Added 4 intermediate block manipulation tasks (`g1d_assemble_block_arch`, `g1d_build_block_tower`, `g1d_copy_block_row_by_card`, `g1d_push_block_to_zone`), experts, reward checks, and procedural studio scenes (`real2sim/scenes/blocks_studio{,_alt}/`, `env_cfg/g1d_blocks_studio{,_alt}.yml`).
- **Expanded Affordance & Commercial Object Pools**:
  - Added verified Dex1-1 R96 affordance pool (`dex1_affordance_pool_r96.json`), SAff-95 Sharpa/Wuji pools, R80/R96 receptacles, and 19D wholebody affordance plugins (`g1d_put_anything_in_affordance.py`, `g1d_sort_anything_wb.py`).

### Changed
- Optimized Sharpa Wave 61D X-Anything experts (`scripts/g1d/affordance_dexhand.py`, `scripts/dexhands/x_anything_sharpa.py`) with waist-yaw IK-verified carry/place, collision-free handover taker pinch, wide-bottle slip prevention, real torso lift limits, and Route A `place`/`put_in`/`handover` plugins.
- Fixed live tray pose tracking in `block_sort_actions` and scaled `env.size` in `_block_atomic.py`.
- Added read-only USD directory fallback and multi-visual hand material binding in `env/robot_manager/robot_config/_g1d_dexhands.py`.
- Updated `scripts/datagen/CONTRACT.md`, `scripts/g1d/dex1_camera/README.md`, and `scripts/check.sh`.

## [v2026.11.27] - 2026-11-27

### Added
- **Object Affordance Pipeline (M1–M3)**:
  - Offline Stage 1 geometric antipodal grasp sampling, Stage 2 Isaac Sim physical verification, and Stage 3 multi-view VLM/3D part semantic tagging (`scripts/objects/affordance.py`, `affordance_vlm.py`, `verify_affordance_sim.py`).
  - Downstream `part_tag`-aware grasp selection and task planners (`scripts/g1d/affordance_grasp.py`, `scripts/datagen/plugins/g1d_{pick,place}_anything_affordance.py`).
- **Sharpa Wave Dexterous Hand Affordance & Wholebody Pipelines**:
  - 22-DoF/hand multi-primitive grasp annotation, tactile closed-loop verification, and online planner (`scripts/objects/affordance_dexhand.py`, `verify_affordance_dexhand_sim.py`, `scripts/g1d/affordance_dexhand.py`, `g1d_pick_anything_sharpa_wave.py`).
  - 61-DoF fixed-base wholebody Sharpa Wave pour-beans and X-Anything experts, plugins, and configs (`scripts/dexhands/{pour_beans,x_anything}_sharpa.py`, `env_cfg/g1d_sharpa_{beans,x_anything}_wb.yml`).
- **19-DoF Fixed-Base Wholebody (`g1d_wb19`) Support**:
  - Decoupled waist-pitch + torso-lift wholebody IK, rate limiting, and X-Anything experts (`scripts/g1d/wholebody_demo.py`, `x_anything_wb.py`, `env_cfg/g1d_wb.yml`, `env_cfg/g1d_beans_rigid_wb.yml`, `tests/test_g1d_wholebody.py`) with 19D LeRobot v3 export support.
- **Opt-In Depth & 2D Affordance Vision Recording**:
  - Zero-overhead-when-off depth, camera intrinsics/extrinsics, and occlusion-aware 2D affordance projection in `ObsManager`, `TiledCaptureManager`, `env/observation_manager/vision_utils.py`, `scripts/datagen/collect.py`, and `export.py`.
- **Expanded Public Commercial Asset Adapters**:
  - Added adapters and CPU unit tests for Poly Haven CC0, MolmoSpaces (THOR & Objaverse), Palatial, USDCraft-10K, ProjectSim, SimReady upstream, and Video2Data (`scripts/objects/`), plus expanded bilingual captions in `object_names.json`.
- **Data Generation & Quality Utilities**:
  - Trajectory twitch diagnostics and export filtering (`scripts/datagen/twitch.py`), `flock`-backed dynamic layout pool (`layout_pool.py`), v4.4 `PATTERN_SETTLE` stall-break experts (`place_v44.py`, `sort_v44.py`), and `place_anything_release.py`.

### Changed
- Optimized simulation startup (`setup_scene()` pre-render reduction), rejected-episode storage (skip full image HDF5), `pick_anything_layouts.py` round-based exclusion (`round_pool()`), and AV1 export quality (`preset=8` with 16×16 block residual gate).
- Updated `scripts/check.sh` to cover all newly added CPU test suites with `--import-mode=importlib`.
- Removed obsolete non-school-lab configuration and unused test files.

## [v2026.11.20] - 2026-11-20

### Added
- Initial public release of **OpenFlywheel** (school lab edition), built on RoboDojo and NVIDIA Isaac Sim with optional CPU MuJoCo backend.
- Unitree G1-D bimanual manipulation configs (`env_cfg/g1d_school.yml`), calibrated school lab scene (`real2sim/scenes/real_scene4_school/`), curated basic object set, scripted experts, LeRobot v3 export, and closed-loop evaluation client.
