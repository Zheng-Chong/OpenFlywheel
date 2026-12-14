# Scripted Data Generation Guide

This guide summarizes the simulation data generation pipeline in **OpenFlywheel**.
For the exact trajectory, camera, action, and annotation specification, see [`scripts/datagen/CONTRACT.md`](CONTRACT.md).

## Core Modules

| Stage | Script | Description |
| :-- | :-- | :-- |
| Single-worker collection | `scripts/datagen/collect.py` | Runs a task plugin over generated layouts and writes per-episode HDF5 + quality metadata. |
| Multi-worker batch runner | `scripts/datagen/run_batch.py` | Launches parallel `collect.py` workers across GPUs with dynamic layout pooling (`layout_pool.py`). |
| Dexterous-hand policy gate | `scripts/datagen/dexhand_policy.py` | Ensures dexterous-hand runs use optimized plugins (`OFW_EXPERT_MODE=optimized`). |
| Trajectory audit & twitch filter | `scripts/datagen/audit.py`, `twitch.py` | Checks trajectory smoothness, joint limits, and filters twitchy episodes before export. |
| Offline imaging quality scan | `scripts/datagen/imaging_quality.py` | Audits camera exposure, whiteout, and blur bounds across collected datasets. |
| Per-frame annotations | `scripts/datagen/annotate.py` | Optional `--annotate` recording for 2D target bounding boxes and hindsight grasp points. |
| Replay verification | `scripts/datagen/replay.py` | Replays exported trajectories in simulation to verify action/state consistency. |
| LeRobot v3 export | `scripts/datagen/export.py` | Exports verified HDF5 episodes into LeRobot v3 datasets (Parquet + AV1/H.264 videos). |

## Quick Usage

```bash
# 1. Collect episodes with a task plugin (Isaac Sim GPU environment)
python scripts/datagen/collect.py   --task g1d_pick_anything   --plugin g1d_pick_anything_affordance   --env-cfg g1d_school   --out output/datagen/pick_run

# 2. Optional vision/annotation flags (zero overhead when off)
#   --collect-depth            record depth maps (OFW_COLLECT_DEPTH=1)
#   --collect-camera-matrices  record camera intrinsics/extrinsics (OFW_COLLECT_CAMERA_MATRICES=1)
#   --collect-affordance       record 2D projected affordance heatmaps/bboxes (OFW_COLLECT_AFFORDANCE=1)
#   --annotate                 record per-frame target boxes & hindsight grasps

# 3. Export verified episodes to LeRobot v3 format
python scripts/datagen/export.py --in output/datagen/pick_run --out output/lerobot/pick_run
```

## CPU Verification

```bash
bash scripts/check.sh
```
