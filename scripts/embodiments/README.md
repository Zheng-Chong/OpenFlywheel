# Embodiment Assembly & Local Versioned Store Guide

Tools for assembling single-hand or dual-hand dexterous hand URDFs onto the Unitree G1-D dual-arm torso and iterating on immutable local revisions without modifying repository code.

## Directory Layout

Under `OFW_EMBODIMENTS_DIR` (default `~/.openflywheel/embodiments`):

```text
~/.openflywheel/embodiments/<embodiment_id>/
  workspace/
    embodiment.yaml      # Optional preset, wrist mount extrinsics, and actuator overrides
    urdf/                # Single-hand URDF + meshes, dual-hand URDFs, or full robot URDF
  revisions/
    r0001/               # Immutable build outputs (robot.urdf, meshes, configs, model_contract.json, sha256.json)
  channels/
    draft  -> ../revisions/r0001
    active -> ../revisions/r0001
  state/
    .build.lock
    history.jsonl
```

## Standard Workflow

1. **Initialize a workspace**:
   ```bash
   python -m scripts.embodiments.store init <id> --preset wuji   # preset: generic | wuji | sharpa | sharpa_w01_se | inspire
   ```
2. **Place URDF and mesh files** in `workspace/urdf/`:
   - **Single-hand URDF**: automatically detects left/right hand, mirrors across the XZ plane (`y -> -y`, including joint axes, inertia tensors, and mesh winding), and mounts both hands onto G1-D `left_wrist_yaw_link` / `right_wrist_yaw_link`.
   - **Dual-hand URDFs** or **full-body URDF**: automatically extracts active hand joints and generates configs/contracts.
3. **Build an immutable `draft` revision**:
   ```bash
   python -m scripts.embodiments.store build <id> -m "update thumb link geometry"
   ```
4. **Run isolated simulation verification**:
   ```bash
   OFW_ROBOT_OVERLAY=<id>@draft python ...
   ```
5. **Promote to `active` or roll back**:
   ```bash
   python -m scripts.embodiments.store promote <id> draft -m "smoke test passed"
   python -m scripts.embodiments.store rollback <id> -m "revert to previous revision"
   ```
