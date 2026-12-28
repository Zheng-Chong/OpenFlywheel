"""Unit tests enforcing runtime vs offline layering for `scripts/{g1d,dexhands,objects}`."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from scripts.objects import pkg_layering as pl

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def datagen_closure() -> tuple[set[str], set[str]]:
    return pl.compute_runtime_gdo_files(ROOT, profile="datagen-cli")


@pytest.fixture(scope="module")
def evald_closure() -> tuple[set[str], set[str]]:
    return pl.compute_runtime_gdo_files(ROOT, profile="evald")


@pytest.mark.parametrize("profile", ["datagen-cli", "evald"])
def test_no_runtime_imports_of_known_offline_modules(
    profile: str,
    datagen_closure: tuple[set[str], set[str]],
    evald_closure: tuple[set[str], set[str]],
) -> None:
    runtime_py, runtime_data = datagen_closure if profile == "datagen-cli" else evald_closure
    all_kept = runtime_py | runtime_data

    offline_hits = sorted(m for m in pl.KNOWN_OFFLINE_MODULES if m in runtime_py)
    assert not offline_hits, f"{profile} runtime closure imported offline-only modules: {offline_hits}"

    for pref in pl.OFFLINE_DIR_PREFIXES:
        bad = sorted(f for f in all_kept if f.startswith(pref))
        assert not bad, f"{profile} runtime closure retained offline dir files under {pref}: {bad}"

    bad_make = sorted(f for f in all_kept if f.startswith("scripts/objects/make_") and f.endswith(".py"))
    assert not bad_make, f"{profile} runtime closure retained offline generators: {bad_make}"

    bad_sbatch = sorted(f for f in all_kept if f.endswith(".sbatch"))
    assert not bad_sbatch, f"{profile} runtime closure retained Slurm batch scripts: {bad_sbatch}"


@pytest.mark.parametrize("profile", ["datagen-cli", "evald"])
def test_closure_is_self_contained(
    profile: str,
    datagen_closure: tuple[set[str], set[str]],
    evald_closure: tuple[set[str], set[str]],
) -> None:
    runtime_py, _ = datagen_closure if profile == "datagen-cli" else evald_closure
    for rel in sorted(runtime_py):
        pkg_prefix = None
        for gdo_dir in pl.GDO_DIRS:
            if rel.startswith(gdo_dir + "/"):
                pkg_prefix = gdo_dir.replace("/", ".")
                break
        for mod in pl.parse_python_imports(ROOT, ROOT / rel, resolve_bare_in_pkg=pkg_prefix):
            if mod.startswith(pl.GDO_PREFIXES):
                resolved = pl._mod_to_file(ROOT, mod)
                if resolved is not None:
                    dep_rel = resolved.relative_to(ROOT).as_posix()
                    assert dep_rel in runtime_py, (
                        f"{profile}: {rel} imports {mod} ({dep_rel}) which is missing from closure"
                    )


def test_required_runtime_data_and_profile_boundary(
    datagen_closure: tuple[set[str], set[str]],
    evald_closure: tuple[set[str], set[str]],
) -> None:
    dg_py, dg_data = datagen_closure
    ev_py, ev_data = evald_closure

    common_required_py = {
        "scripts/dexhands/_blocks_common.py",
        "scripts/dexhands/blocks_sharpa.py",
        "scripts/dexhands/blocks_wuji.py",
        "scripts/dexhands/hand_registry.py",
        "scripts/g1d/remote_policy.py",
        "scripts/g1d/scripted_demo.py",
        "scripts/g1d/dex1_camera/geometry.py",
        "scripts/objects/block_patterns.py",
        "scripts/objects/pick_anything.py",
        "scripts/objects/place_anything.py",
    }
    common_required_data = {
        "scripts/dexhands/g1d_sharpa_link_aabbs.json",
        "scripts/dexhands/sharpa_w01_se_collision_hulls.json",
        "scripts/g1d/dex1_camera/mount_lip_profile.json",
        "scripts/g1d/dex1_camera/profile.json",
        "scripts/g1d/dex1_camera/tail_profile.json",
        "scripts/objects/handover_anything_pool.json",
        "scripts/objects/open_anything_pool.json",
        "scripts/objects/pick_anything_pool.json",
        "scripts/objects/place_anything_receptacles.json",
        "scripts/objects/sharpa_x_anything_pool_saff95.json",
    }
    assert common_required_py <= dg_py
    assert common_required_py <= ev_py
    assert common_required_data <= dg_data
    assert common_required_data <= ev_data

    # datagen-cli retains object_names.{py,json} because *_layouts.py run via ofw-datagen / *-build.sbatch.
    assert "scripts/objects/object_names.py" in dg_py
    assert "scripts/objects/object_names.json" in dg_data
    # evald (shared by ofw-evald & ofw-collectd) does not invoke layout generators.
    assert "scripts/objects/object_names.py" not in ev_py
    assert "scripts/objects/object_names.json" not in ev_data


def _copy_gdo_tree(dst: Path) -> None:
    for gdo_dir in pl.GDO_DIRS:
        shutil.copytree(
            ROOT / gdo_dir,
            dst / gdo_dir,
            ignore=shutil.ignore_patterns("__pycache__"),
        )


def test_prune_stage_dry_run_both_profiles(tmp_path: Path) -> None:
    for profile, min_raw_reduction in (("datagen-cli", 25.0), ("evald", 60.0)):
        stage = tmp_path / profile
        _copy_gdo_tree(stage)
        stats = pl.prune_stage(ROOT, stage, profile=profile, label=profile)

        assert stats["reduction_pct"] >= min_raw_reduction, stats
        assert not (stage / "scripts/g1d/calib_toolkit").exists()
        assert not (stage / "scripts/dexhands/evidence").exists()
        assert not (stage / "scripts/dexhands/licenses").exists()
        assert not (stage / "scripts/objects/sculta_recipes").exists()
        assert not list(stage.rglob("*.sbatch"))
        assert not list(stage.rglob("*_verified.json"))
        for offline_mod in pl.KNOWN_OFFLINE_MODULES:
            assert not (stage / offline_mod).exists(), f"{profile} leaked {offline_mod}"

        py_files, data_files = pl.compute_runtime_gdo_files(ROOT, profile=profile)
        for rel in py_files | data_files:
            assert (stage / rel).is_file(), f"{profile} pruned required runtime file {rel}"

    # Verify missing required file fails loudly rather than silently shipping a broken release.
    broken = tmp_path / "broken"
    _copy_gdo_tree(broken)
    (broken / "scripts/dexhands/_blocks_common.py").unlink()
    with pytest.raises(RuntimeError, match="missing in"):
        pl.prune_stage(ROOT, broken, profile="datagen-cli")


def test_deploy_sh_invokes_pkg_layering() -> None:
    if not (ROOT / "scripts/cluster/deploy/deploy.sh").exists():
        pytest.skip("cluster deploy.sh not included in public repo")
    deploy_sh = (ROOT / "scripts/cluster/deploy/deploy.sh").read_text(encoding="utf-8")
    assert 'pkg_layering.py" prune "$root" "$stage" --profile datagen-cli' in deploy_sh
    assert 'pkg_layering.py" prune "$root" "$code" --profile evald' in deploy_sh
