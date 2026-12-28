"""CPU guard: dexterous-hand collection stays on the optimized expert path (scripts/datagen/dexhand_policy.py)."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from scripts.datagen import dexhand_policy as policy

ROOT = Path(__file__).resolve().parents[2]
PLUGINS = ROOT / "scripts" / "datagen" / "plugins"
BASE_RE = re.compile(r"from scripts\.datagen\.plugins import (\w+) as base")


def _source(name: str) -> str:
    return (PLUGINS / f"{name}.py").read_text()


def _dexhand_plugins() -> list[str]:
    out = []
    for path in sorted(PLUGINS.glob("g1d_*.py")):
        text = path.read_text().lower()
        if any(tok in path.stem for tok in ("sharpa", "wuji", "inspire")) or any(
            tok in text for tok in ("affordance_dexhand", "x_anything_sharpa", "x_anything_wuji")
        ):
            out.append(path.stem)
    return out


def _calls_expert_mode(name: str, seen: frozenset[str] = frozenset()) -> bool:
    text = _source(name)
    if "resolve_expert_mode" in text:
        return True
    match = BASE_RE.search(text)
    return bool(match and match.group(1) not in seen and _calls_expert_mode(match.group(1), seen | {name}))


def test_every_dexhand_plugin_is_classified():
    known = set(policy.OPTIMIZED_PLUGINS) | set(policy.LEGACY_PLUGINS) | set(policy.PENDING_PLUGINS)
    missing = [name for name in _dexhand_plugins() if name not in known]
    assert not missing, f"classify these in dexhand_policy.OPTIMIZED_PLUGINS / LEGACY_PLUGINS: {missing}"


def test_classified_plugins_exist_and_replacements_are_optimized():
    for name in (*policy.OPTIMIZED_PLUGINS, *policy.LEGACY_PLUGINS, *policy.PENDING_PLUGINS):
        assert (PLUGINS / f"{name}.py").exists(), name
    groups = (set(policy.OPTIMIZED_PLUGINS), set(policy.LEGACY_PLUGINS), set(policy.PENDING_PLUGINS))
    assert sum(len(g) for g in groups) == len(set().union(*groups))
    for legacy, replacement in policy.LEGACY_PLUGINS.items():
        assert replacement is None or replacement in policy.OPTIMIZED_PLUGINS, (legacy, replacement)


@pytest.mark.parametrize("name", sorted(policy.OPTIMIZED_PLUGINS))
def test_optimized_plugins_use_the_expert_mode_switch(name):
    assert _calls_expert_mode(name), f"{name} must resolve OFW_EXPERT_MODE via resolve_expert_mode()"


@pytest.mark.parametrize(
    "path",
    [
        "scripts/g1d/affordance_dexhand.py",
        "scripts/dexhands/cup_grasp_demo.py",
        "scripts/dexhands/block_pattern_demo.py",
    ],
)
def test_expert_mode_defaults_to_optimized(path):
    text = (ROOT / path).read_text()
    assert re.search(r"OFW_EXPERT_MODE[\"']?\s*,\s*[\"']optimized[\"']", text) or re.search(
        r"(EXPERT_MODE_ENV|DEFAULT_EXPERT_MODE)[^\n]*optimized", text
    ), f"{path}: default expert mode must stay 'optimized'"


def test_affordance_dexhand_resolver_defaults_to_optimized(monkeypatch):
    affordance_dexhand = pytest.importorskip("scripts.g1d.affordance_dexhand")
    monkeypatch.delenv("OFW_EXPERT_MODE", raising=False)
    assert affordance_dexhand.resolve_expert_mode() == "optimized"
    assert policy.resolve_expert_mode({}) == "optimized"


@pytest.mark.parametrize(
    ("env_cfg", "hand"),
    [
        ("g1d_sharpa_x_anything_wb", "sharpa_wave"),
        ("g1d_wuji_hand2_1", "wuji_hand2_1"),
        ("g1d_inspire_rh56dftp", "inspire_rh56dftp"),
        ("g1d_beans_collect", None),
        ("does_not_exist", None),
    ],
)
def test_detect_hand_from_env_cfg(env_cfg, hand):
    assert policy.detect_hand(env_cfg) == hand


def test_optimized_plugin_passes_and_records():
    d = policy.evaluate("g1d_pick_anything", "g1d_pick_anything_sharpa_wave", "x", hand="sharpa_wave", environ={})
    assert d.ok and d.status == "optimized" and not d.warnings
    rec = d.record()
    assert rec["expert_mode"] == "optimized" and rec["hand"] == "sharpa_wave"
    assert rec["policy_version"] == policy.POLICY_VERSION


def test_runtime_resolved_plugin_accepts_any_registered_hand():
    for hand in ("sharpa_wave", "wuji_hand2_2", "inspire_rh56dftp", "future_hand"):
        d = policy.evaluate("g1d_pick_anything", "g1d_pick_anything_affordance", "x", hand=hand, environ={})
        assert d.ok and not d.warnings, hand


def test_legacy_plugin_refused_with_replacement_hint():
    d = policy.evaluate("g1d_pick_anything", "g1d_pick_anything_sharpa", "x", hand="sharpa_wave", environ={})
    assert not d.ok and "g1d_pick_anything_sharpa_wave" in d.error
    d = policy.evaluate(
        "g1d_pick_anything", "g1d_pick_anything_sharpa", "x", hand="sharpa_wave", environ={}, allow_legacy=True
    )
    assert d.ok and d.warnings and d.record()["overrides"]["allow_legacy_dexhand"]


def test_legacy_without_replacement_warns_only(monkeypatch):
    # g1d_pour_beans_plus_sharpa now has an optimized replacement (g1d_pour_beans_plus_sharpa_wave)
    d_rep = policy.evaluate("g1d_pour_beans_plus", "g1d_pour_beans_plus_sharpa", "x", hand="sharpa_wave", environ={})
    assert not d_rep.ok and d_rep.status == "legacy" and "g1d_pour_beans_plus_sharpa_wave" in d_rep.error
    d_opt = policy.evaluate(
        "g1d_pour_beans_plus", "g1d_pour_beans_plus_sharpa_wave", "x", hand="sharpa_wave", environ={}
    )
    assert d_opt.ok and d_opt.status == "optimized" and not d_opt.warnings
    # A legacy plugin without an optimized replacement yet still runs with a warning
    monkeypatch.setitem(policy.LEGACY_PLUGINS, "g1d_future_legacy_sharpa", None)
    d = policy.evaluate("g1d_future_task", "g1d_future_legacy_sharpa", "x", hand="sharpa_wave", environ={})
    assert d.ok and d.status == "legacy_no_replacement" and d.warnings


def test_non_dexhand_plugin_on_dexhand_env_refused():
    d = policy.evaluate("g1d_pick_anything", None, "envx", hand="wuji_hand2_1", environ={})
    assert not d.ok and d.status == "unclassified"
    assert "g1d_pick_anything_affordance" in d.error and "g1d_pick_anything_wuji_hand2_1" in d.error


def test_gripper_env_is_untouched():
    d = policy.evaluate("g1d_pick_anything", None, "g1d_beans_collect", hand=None, environ={})
    assert d.ok and d.status == "not_dexhand" and not d.warnings


def test_baseline_mode_refused_for_collection():
    env = {"OFW_EXPERT_MODE": "baseline"}
    d = policy.evaluate("g1d_pick_anything", "g1d_pick_anything_affordance", "x", hand="sharpa_wave", environ=env)
    assert not d.ok and "baseline" in d.error
    d = policy.evaluate(
        "g1d_pick_anything", "g1d_pick_anything_affordance", "x", hand="sharpa_wave", environ=env, allow_baseline=True
    )
    assert d.ok and d.expert_mode == "baseline"
    d = policy.evaluate("g1d_pick_anything", "g1d_pick_anything_affordance", "x", hand=None, environ=env)
    assert d.ok  # the dex1_1 gripper path of a shared plugin has no baseline/optimized split
    with pytest.raises(policy.DexhandPolicyError):
        policy.evaluate("g1d_pick_anything", None, "x", hand=None, environ={"OFW_EXPERT_MODE": "fast"})


def test_enforce_exits_with_message(capsys, monkeypatch):
    with pytest.raises(SystemExit, match="legacy dexhand expert"):
        policy.enforce("g1d_pick_anything", "g1d_pick_anything_sharpa", "x", hand="sharpa_wave", environ={})
    with pytest.raises(SystemExit, match="g1d_pour_beans_plus_sharpa_wave"):
        policy.enforce("g1d_pour_beans_plus", "g1d_pour_beans_plus_sharpa", "x", hand="sharpa_wave", environ={})
    monkeypatch.setitem(policy.LEGACY_PLUGINS, "g1d_future_legacy_sharpa", None)
    policy.enforce("g1d_future_task", "g1d_future_legacy_sharpa", "x", hand="sharpa_wave", environ={})
    assert "no optimized dexhand expert yet" in capsys.readouterr().out


def test_collect_and_run_batch_wire_the_policy():
    collect = (ROOT / "scripts/datagen/collect.py").read_text()
    run_batch = (ROOT / "scripts/datagen/run_batch.py").read_text()
    assert "dexhand_policy.enforce(" in collect and "dexhand=dexhand.record()" in collect
    assert run_batch.count("dexhand_policy.enforce(") == 2  # new run and --resume
    for flag in ("--allow-legacy-dexhand", "--allow-baseline-expert"):
        assert flag in collect and run_batch.count(flag) >= 2  # parser + forwarded to collect.py
