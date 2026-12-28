"""Deep CPU tests for P1 Immutable Expert Releases, symbol-scoped scripted_demo drift isolation,
admission gates, and ofw-filler `expert_ref` + auto-finalize integration."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datagen import experts  # noqa: E402

SYNTH_TREE = {
    "scripts/datagen/plugins/task_a.py": (
        "from scripts.g1d import scripted_demo as demo\n"
        'ACCEPTANCE = "a_v1"\n'
        "def run(env):\n"
        "    return demo.Limiter(env), demo.task_a_actions(env)\n"
    ),
    "scripts/datagen/plugins/task_b.py": (
        "from scripts.g1d import scripted_demo as demo\n"
        'TASK = "task_b"\n'
        'ACCEPTANCE = "b_v1"\n'
        "def run(env):\n"
        "    return demo.DEMOS[TASK](env)\n"
    ),
    "scripts/g1d/scripted_demo.py": (
        "from scripts.objects import mod_a, mod_b, mod_unused\n"
        "RATE = 0.8\n"
        "class Limiter:\n"
        "    def __init__(self, env): self.r = RATE\n"
        "def task_a_actions(env):\n"
        "    return mod_a.helper(env)\n"
        "def task_b_actions(env):\n"
        "    return mod_b.helper(env)\n"
        "DEMOS = {\n"
        '    "task_a": task_a_actions,\n'
        '    "task_b": task_b_actions,\n'
        '    "pick_bucket": lambda env: __import__("scripts.g1d.pick_bucket_demo").actions(env),\n'
        "}\n"
    ),
    "scripts/objects/mod_a.py": "def helper(env): return 1\n",
    "scripts/objects/mod_b.py": "def helper(env): return 2\n",
    "scripts/objects/mod_unused.py": "def unused(): return 3\n",
    "scripts/g1d/pick_bucket_demo.py": "def actions(env): return 4\n",
}


def test_symbol_scoped_scripted_demo_eliminates_unrelated_drift() -> None:
    sources_a, syms_a = experts.scoped_fingerprint("task_a", SYNTH_TREE.get, task="task_a")
    assert sorted(sources_a) == [
        "scripts/datagen/plugins/task_a.py",
        "scripts/g1d/scripted_demo.py",
        "scripts/objects/mod_a.py",
    ]
    assert "scripts/objects/mod_b.py" not in sources_a
    assert "scripts/objects/mod_unused.py" not in sources_a
    assert "scripts/g1d/pick_bucket_demo.py" not in sources_a
    assert set(syms_a["scripts/g1d/scripted_demo.py"]) == {"Limiter", "RATE", "task_a_actions"}

    # Task B via DEMOS[TASK] pulls ONLY mod_b, NOT mod_a or pick_bucket_demo
    sources_b, syms_b = experts.scoped_fingerprint("task_b", SYNTH_TREE.get, task="task_b")
    assert sorted(sources_b) == [
        "scripts/datagen/plugins/task_b.py",
        "scripts/g1d/scripted_demo.py",
        "scripts/objects/mod_b.py",
    ]
    assert "DEMOS" in syms_b["scripts/g1d/scripted_demo.py"]
    assert "task_b_actions" in syms_b["scripts/g1d/scripted_demo.py"]
    assert "task_a_actions" not in syms_b["scripts/g1d/scripted_demo.py"]

    # Register immutable release for task_a
    m = {"experts": {}, "releases": {}}
    entry = experts.release(
        m,
        task="task_a",
        plugin="task_a",
        commit="a" * 40,
        summary="initial task_a release",
        env_cfg="g1d",
        gate_metrics={
            "layout_set": "probe-20",
            "attempts": 20,
            "accepted": 18,
            "replay_max_err": 0.01,
            "twitch_flagged": 0,
        },
        read=SYNTH_TREE.get,
    )
    assert experts.drift(entry, read=SYNTH_TREE.get) == []

    # Editing unrelated mod_b.py or mod_unused.py causes ZERO drift on task_a!
    edited_other_mod = dict(SYNTH_TREE, **{"scripts/objects/mod_b.py": "def helper(env): return 999\n"})
    assert experts.drift(entry, read=edited_other_mod.get) == []

    # Editing unrelated task_b_actions() INSIDE scripted_demo.py causes ZERO drift on task_a!
    edited_sd_b = dict(
        SYNTH_TREE,
        **{
            "scripts/g1d/scripted_demo.py": SYNTH_TREE["scripts/g1d/scripted_demo.py"].replace(
                "return mod_b.helper(env)", "return mod_b.helper(env) + 42"
            )
        },
    )
    assert experts.drift(entry, read=edited_sd_b.get) == []

    # Editing shared Limiter/RATE INSIDE scripted_demo.py DOES catch drift on task_a!
    edited_sd_rate = dict(
        SYNTH_TREE,
        **{
            "scripts/g1d/scripted_demo.py": SYNTH_TREE["scripts/g1d/scripted_demo.py"].replace(
                "RATE = 0.8", "RATE = 0.6"
            )
        },
    )
    assert experts.drift(entry, read=edited_sd_rate.get) == ["scripts/g1d/scripted_demo.py"]


def test_real_repo_scripted_demo_isolation() -> None:
    """Verify on the REAL repo that editing towel_fold causes zero drift on g1d_sort_blocks_by_color."""
    real_reader = experts.reader()
    src_sort, sym_sort = experts.scoped_fingerprint(
        "g1d_sort_blocks_by_color", real_reader, task="g1d_sort_blocks_by_color"
    )
    assert "scripts/objects/towel_fold.py" not in src_sort
    assert "scripts/objects/open_anything.py" not in src_sort
    assert "scripts/g1d/pick_bucket_demo.py" not in src_sort
    assert "scripts/objects/block_sorting.py" in src_sort

    entry = {
        "task": "g1d_sort_blocks_by_color",
        "plugin": "g1d_sort_blocks_by_color",
        "sources": src_sort,
        "source_symbols": sym_sort,
    }
    real_sd = real_reader("scripts/g1d/scripted_demo.py")
    assert real_sd is not None
    mutated_sd = real_sd.replace("def fold_towel_actions(", "def fold_towel_actions(\n    # benign comment\n")
    # Also mutate body of fold_towel_actions so AST actually changes
    mutated_sd = mutated_sd.replace('print(f"[scripted_demo] wipe done:', 'print(f"[scripted_demo] wipe done MUTATED:')

    def patched_reader(p: str):
        if p == "scripts/g1d/scripted_demo.py":
            return mutated_sd
        if p == "scripts/objects/towel_fold.py":
            return "# mutated unrelated object module\n"
        return real_reader(p)

    assert experts.drift(entry, read=patched_reader) == []


def test_independent_release_streams_and_admission_gate() -> None:
    m = {"experts": {}, "releases": {}}
    # Reject failing admission gates
    with pytest.raises(experts.ExpertError, match="success_rate"):
        experts.release(
            m,
            task="task_a",
            plugin="task_a",
            commit="a" * 40,
            summary="low sr",
            env_cfg="g1d",
            gate_metrics={"layout_set": "p20", "attempts": 20, "accepted": 5},
            read=SYNTH_TREE.get,
        )
    with pytest.raises(experts.ExpertError, match="twitch_flagged"):
        experts.release(
            m,
            task="task_a",
            plugin="task_a",
            commit="a" * 40,
            summary="twitch",
            env_cfg="g1d",
            gate_metrics={"layout_set": "p20", "attempts": 20, "accepted": 18, "twitch_flagged": 2},
            read=SYNTH_TREE.get,
        )
    with pytest.raises(experts.ExpertError, match="replay_max_err"):
        experts.release(
            m,
            task="task_a",
            plugin="task_a",
            commit="a" * 40,
            summary="high replay err",
            env_cfg="g1d",
            gate_metrics={"layout_set": "p20", "attempts": 20, "accepted": 18, "replay_max_err": 0.25},
            read=SYNTH_TREE.get,
        )

    # Same task + plugin on two different embodiments gets independent v1 versions!
    e_g1d = experts.release(
        m,
        task="task_a",
        plugin="task_a",
        commit="a" * 40,
        summary="g1d release 1",
        env_cfg="g1d",
        embodiment="g1d",
        asset_library_release=169,
        code_bundle="/shared/experts/alice/code/task_a_v1.tar.gz",
        asset_needs="/etc/ofw-cluster/needs/task_a.txt",
        gate_metrics={"layout_set": "p20", "attempts": 20, "accepted": 18, "replay_max_err": 0.01, "twitch_flagged": 0},
        read=SYNTH_TREE.get,
    )
    e_sharpa = experts.release(
        m,
        task="task_a",
        plugin="task_a",
        commit="a" * 40,
        summary="sharpa release 1",
        env_cfg="g1d",
        embodiment="g1d_sharpa_wave",
        robot_overlay="sharpa_wave@r0001",
        code_bundle="/shared/experts/alice/code/task_a_sharpa_v1.tar.gz",
        gate_metrics={"layout_set": "p20", "attempts": 20, "accepted": 17, "replay_max_err": 0.02, "twitch_flagged": 0},
        read=SYNTH_TREE.get,
    )
    assert e_g1d["release_id"] == "task_a/task_a:g1d@v1"
    assert e_sharpa["release_id"] == "task_a/task_a:g1d_sharpa_wave@v1"

    # Duplicate exact release rejected
    with pytest.raises(experts.ExpertError, match="already has this exact release"):
        experts.release(
            m,
            task="task_a",
            plugin="task_a",
            commit="a" * 40,
            summary="dup",
            env_cfg="g1d",
            embodiment="g1d",
            asset_library_release=169,
            gate_metrics={"layout_set": "p20", "attempts": 20, "accepted": 18},
            read=SYNTH_TREE.get,
        )

    # Ambiguous without embodiment raises clear error; exact ref resolves cleanly
    with pytest.raises(experts.ExpertError, match="ambiguous"):
        experts.resolve_ref("task_a/task_a@v1", manifest=m)
    assert experts.resolve_ref("task_a/task_a:g1d@v1", manifest=m)["embodiment"] == "g1d"

    # collect.py style `experts.record(task, full_ref)` works seamlessly
    rec = experts.record("task_a", "task_a/task_a:g1d@v1", manifest=m, read=SYNTH_TREE.get)
    assert rec["release_id"] == "task_a/task_a:g1d@v1"
    assert rec["drift"] == []

    # pre_upload_check._known_experts recognizes immutable release_ids
    exp_file = Path(ROOT / "scripts/datagen/experts.json")
    assert exp_file.is_file()
    known = experts.known_expert_refs(m)
    assert "task_a/task_a:g1d@v1" in known
    assert "task_a/task_a:g1d_sharpa_wave@v1" in known


def test_dexhand_policy_enforced_in_admission_gate() -> None:
    """Using a legacy gripper plugin on a real Sharpa Wave env_cfg MUST fail admission gate,
    while the optimized Sharpa plugin MUST pass."""
    passed, norm, errs = experts.evaluate_gate_metrics(
        task="g1d_pick_anything",
        plugin="g1d_pick_anything",
        env_cfg="g1d_sharpa_x_anything_wb",
        gate_metrics={"layout_set": "probe-10", "attempts": 10, "accepted": 9},
    )
    assert not passed
    assert any("dexhand_policy" in e for e in errs)
    assert norm["dexhand_policy"]["status"] == "fail"

    ok_passed, ok_norm, ok_errs = experts.evaluate_gate_metrics(
        task="g1d_pick_anything",
        plugin="g1d_pick_anything_sharpa_wave",
        env_cfg="g1d_sharpa_x_anything_wb",
        gate_metrics={"layout_set": "probe-10", "attempts": 10, "accepted": 9, "twitch_flagged": 0},
    )
    assert ok_passed, ok_errs
    assert ok_norm["dexhand_policy"]["status"] == "pass"
    assert ok_norm["dexhand_policy"]["hand_key"] == "sharpa_wave"


def test_direct_demos_import_local_function_import_and_dedup_on_unrelated_edit() -> None:
    tree = {
        "scripts/datagen/plugins/direct_task.py": (
            "from scripts.g1d.scripted_demo import DEMOS as D\n"
            'TASK = "direct_task"\n'
            'ACCEPTANCE = "d_v1"\n'
            "def run(env):\n"
            "    return D[TASK](env)\n"
        ),
        "scripts/g1d/scripted_demo.py": (
            "from scripts.objects import mod_unused\n"
            "def direct_actions(env):\n"
            "    from scripts.objects import local_dep\n"
            "    return local_dep.go(env)\n"
            "def other_actions(env):\n"
            "    return mod_unused.nope()\n"
            'DEMOS = {"direct_task": direct_actions, "other": other_actions}\n'
        ),
        "scripts/objects/local_dep.py": "def go(env): return 1\n",
        "scripts/objects/mod_unused.py": "def nope(): return 0\n",
    }
    sources, syms = experts.scoped_fingerprint("direct_task", tree.get, task="direct_task")
    assert sorted(sources) == [
        "scripts/datagen/plugins/direct_task.py",
        "scripts/g1d/scripted_demo.py",
        "scripts/objects/local_dep.py",
    ]
    assert "scripts/objects/mod_unused.py" not in sources
    assert set(syms["scripts/g1d/scripted_demo.py"]) == {"DEMOS", "direct_actions"}

    # Editing an unrelated function in scripted_demo.py MUST still be deduplicated by release()!
    m = {"experts": {}, "releases": {}}
    experts.release(
        m,
        task="direct_task",
        plugin="direct_task",
        commit="a" * 40,
        summary="v1",
        env_cfg="g1d",
        gate_metrics={"layout_set": "p10", "attempts": 10, "accepted": 9},
        read=tree.get,
    )
    edited_tree = dict(
        tree,
        **{
            "scripts/g1d/scripted_demo.py": tree["scripts/g1d/scripted_demo.py"].replace(
                "return mod_unused.nope()", "return mod_unused.nope() + 123"
            )
        },
    )
    with pytest.raises(experts.ExpertError, match="already has this exact release"):
        experts.release(
            m,
            task="direct_task",
            plugin="direct_task",
            commit="b" * 40,
            summary="bogus dup after unrelated edit",
            env_cfg="g1d",
            gate_metrics={"layout_set": "p10", "attempts": 10, "accepted": 9},
            read=edited_tree.get,
        )
