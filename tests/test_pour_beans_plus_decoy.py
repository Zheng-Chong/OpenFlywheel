from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from env.scene_manager.objects.granular import (
    POUR_BEANS_CUP_CONTACT,
    POUR_BEANS_DEFAULT_PHYSICS,
    POUR_BEANS_SOURCE_CUP_OFFSETS,
    POUR_BEANS_TARGET_CUP_OFFSETS,
)
from scripts.datagen import pour_beans_plus_layouts as layouts

ROOT = Path(__file__).resolve().parents[1]
RECIPE_PATH = ROOT / "scripts" / "datagen" / "recipes" / "g1d_pour_beans_plus_v3_decoy.json"


def _make_stub_generator(tmp_path: Path):
    cups = layouts.Cups(
        json.loads(layouts.POOL.read_text(encoding="utf-8")),
        json.loads(layouts.GRASPS.read_text(encoding="utf-8")),
    )
    templates = json.loads(layouts.INSTRUCTIONS.read_text(encoding="utf-8"))
    stub_template = {
        "Room": {
            "category": "office",
            "default_pos": [0.0, 0.0, 0.0],
            "default_ori": [1.0, 0.0, 0.0, 0.0],
            "table_height": 0.715,
        },
        "Rigid": {
            "plastic_cup": [
                {
                    "category": "plastic_cup",
                    "category_idx": 0,
                    "label": "source_cup",
                    "default_pos": [0.0, 0.0, 0.715],
                    "default_ori": [1.0, 0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "physics": {"type": "rigid"},
                    "visual": {},
                }
            ]
        },
        "Fluid": {
            "wuliangye": [
                {
                    "category": "wuliangye",
                    "default_pos": [0.0, 0.0, 0.715],
                    "default_ori": [1.0, 0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "physics": {},
                    "visual": {},
                }
            ]
        },
    }
    for scene in layouts.SCENES:
        p = tmp_path / layouts.TEMPLATE.format(scene=scene)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stub_template), encoding="utf-8")

    # Minimal synthetic grain pack (4000 grains inside a cylinder)
    rng = np.random.default_rng(42)
    n = 4000
    rad = 0.035 * np.sqrt(rng.random(n))
    ang = rng.uniform(0, 2 * math.pi, n)
    pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.004, 0.17, n)])
    pose = np.hstack([pts, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))])
    corners = ((-3.5e-3, 3.5e-3), (-2.4e-3, 2.4e-3), (-2.3e-3, 2.3e-3))
    hull = np.array([[x, y, z] for x in corners[0] for y in corners[1] for z in corners[2]])
    pack_data = {
        "pose": pose,
        "scale": np.ones((n, 3)),
        "mass": np.full(n, 1e-4),
        "hull": hull,
        "volume": 8.92e-8,
        "packing": 0.55,
    }
    for kind in layouts.BEANS:
        pack_path = tmp_path / layouts.BEAN_PACK.format(kind=kind)
        pack_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pack_path, **pack_data)

    gen = layouts.Generator(tmp_path, cups, templates)
    return gen, cups


def test_v3_decoy_recipe_valid_and_curated_pools():
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    cups = layouts.Cups(
        json.loads(layouts.POOL.read_text(encoding="utf-8")),
        json.loads(layouts.GRASPS.read_text(encoding="utf-8")),
    )
    assert recipe["physics_preset"] == "pour_beans_default"
    assert recipe["plugin"] == "g1d_pour_beans_plus_limited"
    st = recipe["strata"][0]
    layouts.check_stratum(st, cups)
    assert st["target_decoy"] == "side_by_side"
    assert len(st["cups"]["target"]) > len(st["cups"]["source"])
    assert len(st["cups"]["source"]) == 8
    assert len(st["cups"]["target"]) == 28
    assert set(st["cups"]["source"]) <= set(cups.train)
    assert set(st["cups"]["target"]) <= set(cups.train)


def test_side_by_side_decoy_and_default_physics_preset(tmp_path: Path):
    gen, cups = _make_stub_generator(tmp_path)
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    st = recipe["strata"][0]
    rows = layouts.recipe_sets(
        {**recipe, "strata": [{**st, "candidates": 30, "target": 15}]},
        cups,
        seed=20261119,
    )
    sides_seen = set()
    with patch.object(
        layouts.appearance,
        "overrides",
        side_effect=lambda loose, choice, lib: ({}, choice["table_top_z"] or loose["top_z"]),
    ):
        for i, (k, _name, levels, pair, scene, clutter) in enumerate(rows):
            opts = layouts.recipe_layout_opts(recipe, k)
            _scene, layout, text = gen.layout(
                f"test/{i}",
                levels,
                "train",
                pair,
                scene=scene,
                clutter=clutter,
                target_decoy=opts["target_decoy"],
                decoy_pool=opts["decoy_pool"],
                physics_preset=opts["physics_preset"],
                source_fill=opts["source_fill"],
                target_fill=opts["target_fill"],
            )
            assert layout["Generalization"]["pour"] == {"source_fill": 0.9, "target_fill": 0.85}
            assert "一颗不剩" not in text["zh"] and "全部" not in text["zh"]
            by_label = {e["label"]: e for grp in layout["Rigid"].values() for e in grp}
            src = by_label["source_cup"]
            tgt = by_label["target_cup"]
            decoy = by_label["distractor_0"]

            # Default physics preset applied to cups and fluid
            for k, v in (POUR_BEANS_CUP_CONTACT | POUR_BEANS_SOURCE_CUP_OFFSETS).items():
                assert src["physics"][k] == v
            for k, v in (POUR_BEANS_CUP_CONTACT | POUR_BEANS_TARGET_CUP_OFFSETS).items():
                assert tgt["physics"][k] == v
                assert decoy["physics"][k] == v
            fluid_phys = layout["Fluid"]["wuliangye"][0]["physics"]
            for k, v in POUR_BEANS_DEFAULT_PHYSICS.items():
                assert fluid_phys[k] == v

            # Side-by-side target decoy geometry & disambiguation
            info = layout["Generalization"]["target_decoy"]
            assert info["mode"] == "side_by_side"
            assert info["cup"] in st["cups"]["target"]
            assert info["cup"] not in (
                layout["Generalization"]["cups"]["source_cup"],
                layout["Generalization"]["cups"]["target_cup"],
            )
            assert 0.12 <= info["center_dist_m"] <= 0.22
            sides_seen.add(info["side"])

            # Both zh and en instructions name target_cup distinctly from source_cup and decoy
            assert (
                layout["Generalization"]["names"]["zh"]["target_cup"]
                != layout["Generalization"]["names"]["zh"]["source_cup"]
            )
            assert (
                layout["Generalization"]["names"]["en"]["target_cup"]
                != layout["Generalization"]["names"]["en"]["source_cup"]
            )
            assert text["zh"] and text["en"]
            assert layout["Generalization"]["physics_preset"] == "pour_beans_default"

    assert sides_seen == {"left", "right"}


def test_limited_sync_steps_eliminates_freeze_frames():
    from types import SimpleNamespace

    from scripts.datagen.plugins import g1d_pour_beans_plus_limited as limited

    arm_l = SimpleNamespace(arm_key="left_arm", grip_key="left_ee")
    arm_r = SimpleNamespace(arm_key="right_arm", grip_key="right_ee")
    limiter = SimpleNamespace(
        arms=[arm_l, arm_r],
        q={"left_arm": np.zeros(7), "right_arm": np.zeros(7)},
        grip={"left_ee": 0.0, "right_ee": 0.0},
        lim={"left_arm": np.tile([-3.0, 3.0], (7, 1)), "right_arm": np.tile([-3.0, 3.0], (7, 1))},
        dq_max=0.0267,
        asked=0.0,
        asked_grip=0.0,
    )
    # Left arm asks for 0.012 rad (< dq_max); right arm asks for 0.040 rad (> dq_max -> needs 2 substeps).
    action = {
        "left_arm": np.full(7, 0.012),
        "right_arm": np.full(7, 0.040),
        "left_ee": [0.0],
        "right_ee": [0.0],
    }
    steps = list(limited.sync_steps(limiter, action))
    assert len(steps) == 2
    # Both arms move smoothly by exactly half on each substep (no freeze frame on left_arm!)
    np.testing.assert_allclose(steps[0]["left_arm"], np.full(7, 0.006))
    np.testing.assert_allclose(steps[1]["left_arm"], np.full(7, 0.012))
    np.testing.assert_allclose(steps[0]["right_arm"], np.full(7, 0.020))
    np.testing.assert_allclose(steps[1]["right_arm"], np.full(7, 0.040))
    assert float(np.abs(steps[0]["right_arm"]).max()) <= limiter.dq_max + 1e-9


def test_limited_sync_steps_empty_arm_relaxation():
    from types import SimpleNamespace

    from scripts.datagen.plugins import g1d_pour_beans_plus_limited as limited

    assert limited.STEP_LIM == 1800
    arm_l = SimpleNamespace(arm_key="left_arm", grip_key="left_ee")
    arm_r = SimpleNamespace(arm_key="right_arm", grip_key="right_ee")
    limiter = SimpleNamespace(
        arms=[arm_l, arm_r],
        q={"left_arm": np.zeros(7), "right_arm": np.zeros(7)},
        grip={"left_ee": 1.0, "right_ee": 1.0},
        lim={"left_arm": np.tile([-3.0, 3.0], (7, 1)), "right_arm": np.tile([-3.0, 3.0], (7, 1))},
        dq_max=0.0267,
        asked=0.0,
        asked_grip=0.0,
    )
    # Both grippers open (> 0.5): 0.050 rad <= 2 * 0.0267 fits in 1 step
    action = {
        "left_arm": np.full(7, 0.050),
        "right_arm": np.full(7, 0.040),
        "left_ee": [1.0],
        "right_ee": [1.0],
    }
    steps = list(limited.sync_steps(limiter, action))
    assert len(steps) == 1
    np.testing.assert_allclose(steps[0]["left_arm"], np.full(7, 0.050))

    # Closing right gripper (1.0 -> 0.0) immediately enforces loaded dq_max on right_arm
    action_close = {
        "left_arm": np.full(7, 0.050),
        "right_arm": np.full(7, 0.080),
        "left_ee": [1.0],
        "right_ee": [0.0],
    }
    steps2 = list(limited.sync_steps(limiter, action_close))
    assert len(steps2) >= 2
