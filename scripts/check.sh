#!/usr/bin/env bash
# CPU checks for OpenFlywheel: bash scripts/check.sh [BASE_REF]
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -n "${1:-}" ] && git rev-parse -q --verify "${1}^{commit}" >/dev/null 2>&1; then
    base="$1"
    files=$(git diff --name-only --diff-filter=ACMR "$base" -- '*.py' | grep -vE '^(third_party|XPolicyLab|real2sim|scripts/g1d/calib_toolkit)/' || true)
    if [ -n "$files" ]; then
        ruff check $files
        ruff format --check $files
    fi
    git diff --check "$base"
fi

python -m pytest -q --import-mode=importlib \
    scripts/datagen \
    scripts/scenes/test_appearance.py \
    scripts/scenes/test_demo_camera.py \
    scripts/scenes/test_reconstruct_3dgs.py \
    scripts/scenes/test_tomography_and_bvh.py \
    scripts/objects/test_manitwin.py \
    scripts/objects/test_gso.py \
    scripts/objects/test_geniesim.py \
    scripts/objects/test_articulated.py \
    scripts/objects/test_robocasa.py \
    scripts/objects/test_sand3d.py \
    scripts/objects/test_fmb.py \
    scripts/objects/test_object_names.py \
    scripts/objects/test_block_patterns.py \
    scripts/objects/test_block_sorting.py \
    scripts/objects/test_block_atomic.py \
    scripts/objects/test_deformable.py \
    scripts/objects/test_cup_profile.py \
    scripts/objects/test_cup_handle.py \
    scripts/objects/test_simready.py \
    scripts/objects/test_place_supports.py \
    scripts/objects/test_affordance.py \
    scripts/objects/test_affordance_2d.py \
    scripts/objects/test_affordance_dexhand.py \
    scripts/objects/test_affordance_vlm.py \
    scripts/objects/test_affordance_wuji.py \
    scripts/objects/test_dexhand_multihand.py \
    scripts/objects/test_release80_pools.py \
    scripts/objects/test_wave6_phase_a.py \
    scripts/objects/test_verify_affordance_dexhand_sim.py \
    scripts/objects/test_sculta_to_usd.py \
    scripts/objects/test_polyhaven_models.py \
    scripts/objects/test_molmospaces_thor.py \
    scripts/objects/test_molmospaces_objaverse.py \
    scripts/objects/test_palatial.py \
    scripts/objects/test_usdcraft.py \
    scripts/objects/test_projectsim.py \
    scripts/objects/test_video2data.py \
    scripts/objects/test_audit_asset_library.py \
    scripts/objects/test_check_object_coldstart.py \
    scripts/objects/test_fanta_genki_beverages.py \
    scripts/objects/test_fix_blindspot_defects.py \
    scripts/objects/test_fix_captions_audit.py \
    scripts/objects/test_fix_objaverse_materials.py \
    scripts/objects/test_optimize_assets.py \
    scripts/objects/test_pkg_layering.py \
    scripts/objects/test_repair_usdcraft_daily_deformable.py \
    scripts/objects/test_sketchfab_soda_cans.py \
    scripts/objects/test_towel_fold.py \
    scripts/objects/test_towel_wipe.py \
    scripts/prototypes/test_genie_bridge.py \
    scripts/g1d/test_pour_half.py \
    scripts/g1d/test_g1d_body.py \
    scripts/g1d/test_head_lidar.py \
    scripts/g1d/test_g1d_blocks_v2_layouts.py \
    scripts/g1d/test_ewam_dex61_eval.py \
    scripts/g1d/test_randomize.py \
    scripts/g1d/test_pick_bucket.py \
    scripts/g1d/test_command_ik.py \
    scripts/g1d/test_smooth.py \
    scripts/g1d/test_wuji_primitives.py \
    scripts/g1d/test_affordance_grasp.py \
    scripts/g1d/test_affordance_dexhand.py \
    scripts/g1d/test_x_anything_wb_affordance.py \
    scripts/embodiments/test_embodiments.py \
    scripts/embodiments/test_query_frame_mass.py \
    scripts/embodiments/test_wrist_closeups.py \
    tests/test_batch2_perf.py \
    tests/test_g1d_wholebody.py \
    tests/test_m3_env_core.py \
    tests/test_multi_backend_phase0.py \
    tests/test_multi_backend_phase1.py \
    tests/test_multi_backend_phase2.py \
    tests/test_multi_backend_phase3.py \
    tests/test_pour_beans_plus_decoy.py \
    tests/test_pour_beans_wholebody.py \
    tests/test_wuji_knit_glove.py \
    env/backends/mujoco \
    scripts/g1d/xense_gripper \
    scripts/dexhands/test_beverage_row_sharpa.py \
    scripts/dexhands/test_blocks_sharpa_mobile.py \
    scripts/dexhands/test_blocks_wuji.py \
    scripts/dexhands/test_closed_loop_primitives.py \
    scripts/dexhands/test_expert_framework.py \
    scripts/dexhands/test_human_limits.py \
    scripts/dexhands/test_humanlike_motion.py \
    scripts/dexhands/test_kinematics_preview_repair.py \
    scripts/dexhands/test_pour_beans_sharpa.py \
    scripts/dexhands/test_pour_beans_sharpa_mobile.py \
    scripts/dexhands/test_pour_water_sharpa.py \
    scripts/dexhands/test_pyramid_bottle_sharpa.py \
    scripts/dexhands/test_x_anything_sharpa.py \
    scripts/dexhands/test_x_anything_wuji.py
echo "checks passed"
