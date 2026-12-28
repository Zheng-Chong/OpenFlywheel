"""Versions and immutable releases of scripted experts: scripts/datagen/experts.json.

Supports two layers in `scripts/datagen/experts.json`:
1. Legacy per-task `experts`: `{task: [{"version": "v1", "plugin": ..., "commit": ..., "sources": ...}]}` (preserved
   for backwards compatibility with historical datasets and `registry.json`).
2. Immutable per-`(task, plugin, embodiment)` `releases`: independently versioned Expert Releases that lock:
   - git `commit` + symbol-scoped `sources` & `source_symbols` (fixing `scripts/g1d/scripted_demo.py` full-aggregation
     false drift so editing unrelated tasks or `scripts/objects/*` modules never drifts other experts),
   - `env_cfg`, canonical `embodiment`, `asset_library_release`, `robot_overlay`,
   - `asset_needs` (+ sha256), `code_bundle` (+ sha256), optional `affordance_tar` / `extra_args`,
   - structured admission `gate_metrics` (fixed layout-set success rate, early-abort breakdown, `dexhand_policy` check,
     open-loop replay deviation, motion twitch check).

Canonical `expert_ref` formats:
  - `<task>/<plugin>:<embodiment>@v<n>`  (exact release stream)
  - `<task>/<plugin>@v<n>`               (per-task/plugin release, or unique match across embodiments)
  - `<task>@v<n>`                        (legacy per-task expert version)

Usage (repo root):
    python scripts/datagen/experts.py list [--task TASK] [--plugin PLUGIN] [--releases]
    python scripts/datagen/experts.py status [--releases]
    python scripts/datagen/experts.py inspect <expert_ref> [--json]
    python scripts/datagen/experts.py check-gate --task TASK --plugin PLUGIN --env-cfg CFG --gate-json FILE
    python scripts/datagen/experts.py release --task TASK --plugin PLUGIN --env-cfg CFG --summary "..." [options]
    python scripts/datagen/experts.py add --task TASK [--plugin PLUGIN] [--commit SHA] --summary "what changed"
    python scripts/datagen/experts.py materialize (--ref REF | --task TASK --version vN) --root RUN_DIR
"""

from __future__ import annotations

import argparse
import ast
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "scripts" / "datagen" / "experts.json"
PLUGINS = "scripts.datagen.plugins"

# Kitchen-sink aggregator modules whose top-level imports span many unrelated tasks.
# Symbol-scoped AST tracing follows ONLY symbols and `scripts.*` imports transitively used by the plugin.
AGGREGATOR_MODULES = frozenset({"scripts.g1d.scripted_demo"})

EXPERT_REF_RE = re.compile(
    r"^(?P<task>[A-Za-z0-9][A-Za-z0-9_-]{0,95})"
    r"(?:/(?P<plugin>[A-Za-z0-9_.-]{1,96})(?::(?P<embodiment>[A-Za-z0-9_.-]{1,64}))?)?"
    r"@(?P<version>v[0-9]+(?:[A-Za-z0-9_.-]*)?)$"
)


class ExpertError(Exception):
    pass


def module_path(module: str) -> str:
    """scripts.g1d.scripted_demo -> scripts/g1d/scripted_demo.py"""
    return "/".join(module.split(".")) + ".py"


def _resolve_import_from(node: ast.ImportFrom, package: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (base_module, [(imported_name, local_alias), ...]) for an ImportFrom node."""
    base = node.module or ""
    if node.level:
        parent = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
        base = ".".join(filter(None, [parent, base]))
    names = [(a.name, a.asname or a.name) for a in node.names]
    return base, names


def imported_modules(source: str, module: str) -> set[str]:
    """The scripts.* modules a module's source imports (absolute and relative imports, `from pkg import mod`)."""
    package = module.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base, names = _resolve_import_from(node, package)
            out.add(base)
            out |= {f"{base}.{orig}" for orig, _ in names}
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__" and node.args:
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                out.add(node.args[0].value)  # scripted_demo.DEMOS["pick_bucket"]
    return {m for m in out if m.startswith("scripts.")}


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    """Extract simple module-level `NAME = "literal"` constants (e.g. `TASK = "g1d_fold_towel"`)."""
    consts: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    consts[t.id] = node.value.value
    return consts


def _aggregator_symbol_requests(
    source: str, module: str, target_agg: str, *, task_hint: str | None = None
) -> tuple[set[str] | None, set[str]]:
    """Inspect `source` for which symbols of `target_agg` it references.

    Returns `(symbols, demo_keys)`:
      - `symbols`: set of attribute/symbol names used from `target_agg`, or `None` if usage is dynamic/opaque
        (signaling fallback to full-module dependency).
      - `demo_keys`: specific string keys accessed via `<agg>.DEMOS[<key>]` when resolvable.
    """
    tree = ast.parse(source)
    package = module.rpartition(".")[0]
    consts = _module_string_constants(tree)
    agg_pkg, _, agg_leaf = target_agg.rpartition(".")

    mod_aliases: set[str] = set()
    direct_symbols: set[str] = set()
    demos_aliases: set[str] = set()
    opaque = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == target_agg:
                    if a.asname:
                        mod_aliases.add(a.asname)
                    else:
                        opaque = True  # bare `import scripts.g1d.scripted_demo` attribute chain
        elif isinstance(node, ast.ImportFrom):
            base, names = _resolve_import_from(node, package)
            if base == target_agg:
                for orig, alias in names:
                    if orig == "*":
                        opaque = True
                    else:
                        direct_symbols.add(orig)
                        if orig == "DEMOS":
                            demos_aliases.add(alias)
            elif base == agg_pkg:
                for orig, alias in names:
                    if orig == agg_leaf:
                        mod_aliases.add(alias)

    if opaque:
        return None, set()
    if not mod_aliases and not direct_symbols:
        return set(), set()

    needed = set(direct_symbols)
    demo_keys: set[str] = set()
    # Track parent nodes to ensure every reference to a module alias is an attribute access (`demo.foo`)
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    def _record_demo_subscript(parent_node: ast.AST | None, target_node: ast.AST) -> None:
        if isinstance(parent_node, ast.Subscript) and parent_node.value is target_node:
            sl = parent_node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                demo_keys.add(sl.value)
            elif isinstance(sl, ast.Name) and sl.id in consts:
                demo_keys.add(consts[sl.id])
            elif task_hint:
                demo_keys.add(task_hint)
        elif task_hint:
            demo_keys.add(task_hint)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in demos_aliases:
                _record_demo_subscript(parent_map.get(node), node)
                continue
            if node.id not in mod_aliases:
                continue
            parent = parent_map.get(node)
            if isinstance(parent, ast.Attribute) and parent.value is node:
                attr = parent.attr
                needed.add(attr)
                if attr == "DEMOS":
                    _record_demo_subscript(parent_map.get(parent), parent)
            elif (
                isinstance(parent, ast.Call)
                and isinstance(parent.func, ast.Name)
                and parent.func.id == "getattr"
                and parent.args
                and parent.args[0] is node
                and len(parent.args) >= 2
                and isinstance(parent.args[1], ast.Constant)
                and isinstance(parent.args[1].value, str)
            ):
                needed.add(parent.args[1].value)
            else:
                # Alias passed as an opaque value (e.g. `helper(demo)`): cannot safely narrow
                return None, set()

    return needed, demo_keys


def _trace_aggregator_module(
    agg_source: str,
    agg_module: str,
    requested_symbols: set[str] | None,
    demo_keys: set[str],
) -> tuple[set[str], dict[str, str]]:
    """Inside an aggregator module (e.g. `scripts.g1d.scripted_demo`), compute:
      1. The exact `scripts.*` modules transitively referenced by `requested_symbols`.
      2. `{symbol: sha256(ast_dump)}` for every transitively reachable top-level symbol in the aggregator.

    If `requested_symbols` is None (opaque usage), falls back to all imports and empty symbol map (full-file mode).
    """
    if requested_symbols is None:
        return imported_modules(agg_source, agg_module), {}

    tree = ast.parse(agg_source)
    package = agg_module.rpartition(".")[0]

    # Map local imported alias -> candidate scripts.* module names
    import_alias_to_mods: dict[str, set[str]] = {}
    # Map top-level symbol name -> list of defining AST statements
    top_defs: dict[str, list[ast.stmt]] = {}
    demos_dict_node: ast.Dict | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                alias = a.asname or a.name.split(".", 1)[0]
                if a.name.startswith("scripts."):
                    import_alias_to_mods.setdefault(alias, set()).add(a.name)
        elif isinstance(stmt, ast.ImportFrom):
            base, names = _resolve_import_from(stmt, package)
            if base.startswith("scripts."):
                for orig, alias in names:
                    mods = import_alias_to_mods.setdefault(alias, set())
                    mods.add(base)
                    mods.add(f"{base}.{orig}")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defs.setdefault(stmt.name, []).append(stmt)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    top_defs.setdefault(t.id, []).append(stmt)
                    if t.id == "DEMOS" and isinstance(stmt.value, ast.Dict):
                        demos_dict_node = stmt.value
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for elt in t.elts:
                        if isinstance(elt, ast.Name):
                            top_defs.setdefault(elt.id, []).append(stmt)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            top_defs.setdefault(stmt.target.id, []).append(stmt)

    def _collect_refs(node: ast.AST) -> tuple[set[str], set[str]]:
        """Return (referenced_names, inline_imported_script_mods) inside an AST subtree."""
        names: set[str] = set()
        dyn_mods: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                names.add(sub.id)
            elif isinstance(sub, ast.Import):
                for a in sub.names:
                    if a.name.startswith("scripts."):
                        dyn_mods.add(a.name)
            elif isinstance(sub, ast.ImportFrom):
                base, imp_names = _resolve_import_from(sub, package)
                if base.startswith("scripts."):
                    dyn_mods.add(base)
                    for orig, _ in imp_names:
                        dyn_mods.add(f"{base}.{orig}")
            elif isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "__import__" and sub.args:
                if isinstance(sub.args[0], ast.Constant) and isinstance(sub.args[0].value, str):
                    if sub.args[0].value.startswith("scripts."):
                        dyn_mods.add(sub.args[0].value)
        return names, dyn_mods

    visited_syms: set[str] = set()
    reachable_mods: set[str] = set()
    symbol_hashes: dict[str, str] = {}
    queue = list(sorted(requested_symbols))

    while queue:
        sym = queue.pop()
        if sym in visited_syms:
            continue
        visited_syms.add(sym)

        # Symbol might itself be a re-exported scripts.* import alias
        if sym in import_alias_to_mods:
            reachable_mods |= import_alias_to_mods[sym]
            symbol_hashes[sym] = digest(f"import:{','.join(sorted(import_alias_to_mods[sym]))}")
            continue

        # Special-case DEMOS dict when specific task key(s) are known
        if sym == "DEMOS" and demos_dict_node is not None and demo_keys:
            matched_vals: list[tuple[str, ast.AST]] = []
            for k_node, v_node in zip(demos_dict_node.keys, demos_dict_node.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str) and k_node.value in demo_keys:
                    matched_vals.append((k_node.value, v_node))
            if matched_vals:
                dumps = []
                for k_str, v_node in sorted(matched_vals, key=lambda kv: kv[0]):
                    dumps.append(f"{k_str}:{ast.dump(v_node, include_attributes=False)}")
                    ref_names, dyn_mods = _collect_refs(v_node)
                    reachable_mods |= dyn_mods
                    for rn in ref_names:
                        if rn in import_alias_to_mods:
                            reachable_mods |= import_alias_to_mods[rn]
                        if rn in top_defs and rn not in visited_syms:
                            queue.append(rn)
                symbol_hashes["DEMOS"] = digest("\n".join(dumps))
                continue

        stmts = top_defs.get(sym)
        if not stmts:
            continue

        symbol_hashes[sym] = digest("\n".join(ast.dump(s, include_attributes=False) for s in stmts))
        for s in stmts:
            ref_names, dyn_mods = _collect_refs(s)
            reachable_mods |= dyn_mods
            for rn in ref_names:
                if rn in import_alias_to_mods:
                    reachable_mods |= import_alias_to_mods[rn]
                if rn in top_defs and rn not in visited_syms:
                    queue.append(rn)

    return reachable_mods, dict(sorted(symbol_hashes.items()))


def reader(commit: str | None = None, root: Path = ROOT):
    """path -> source text or None, from the working tree or from a commit."""
    if commit is None:
        return lambda path: (root / path).read_text(encoding="utf-8") if (root / path).is_file() else None

    def read(path: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "show", f"{commit}:{path}"], cwd=root, text=True, stderr=subprocess.DEVNULL
            )
        except subprocess.CalledProcessError:
            return None

    return read


def _collect_sources(
    plugin: str,
    read,
    *,
    scoped: bool = True,
    task: str | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Return `(files, source_symbols)` for `plugin`.

    When `scoped=True`, imports of `AGGREGATOR_MODULES` (e.g. `scripts.g1d.scripted_demo`) are traced at symbol
    granularity so unrelated `scripts/objects/*` modules and unrelated task functions do not pollute the dependency
    closure or cause false drift.
    """
    plugin_mod = f"{PLUGINS}.{plugin}"
    todo: list[str] = [plugin_mod]
    files: dict[str, str] = {}
    # Aggregator requests accumulated across all non-aggregator modules in the closure
    agg_symbols: dict[str, set[str] | None] = {}
    agg_demo_keys: dict[str, set[str]] = {}
    agg_processed_sig: dict[str, tuple[tuple[str, ...] | None, tuple[str, ...]]] = {}
    source_symbols: dict[str, dict[str, str]] = {}

    def _merge_agg_request(agg_mod: str, syms: set[str] | None, dkeys: set[str]) -> None:
        if agg_mod in agg_symbols and agg_symbols[agg_mod] is None:
            return
        if syms is None:
            agg_symbols[agg_mod] = None
        else:
            agg_symbols.setdefault(agg_mod, set()).update(syms)
        agg_demo_keys.setdefault(agg_mod, set()).update(dkeys)

    while todo or any(
        agg_processed_sig.get(m)
        != (
            None if agg_symbols[m] is None else tuple(sorted(agg_symbols[m])),
            tuple(sorted(agg_demo_keys.get(m, set()))),
        )
        for m in agg_symbols
    ):
        while todo:
            module = todo.pop()
            if scoped and module in AGGREGATOR_MODULES:
                # Reached directly without a symbol request (unlikely); ensure it is queued
                agg_symbols.setdefault(module, None)
                continue
            path = module_path(module)
            if path in files:
                continue
            text = read(path)
            if text is None:
                continue  # a package or a name imported from a module, not a module file
            files[path] = text
            raw_imports = imported_modules(text, module)
            for imp in sorted(raw_imports):
                if scoped and imp in AGGREGATOR_MODULES:
                    syms, dkeys = _aggregator_symbol_requests(text, module, imp, task_hint=task)
                    _merge_agg_request(imp, syms, dkeys)
                else:
                    todo.append(imp)

        for agg_mod in sorted(agg_symbols):
            req_syms = agg_symbols[agg_mod]
            dkeys = agg_demo_keys.get(agg_mod, set())
            sig = (None if req_syms is None else tuple(sorted(req_syms)), tuple(sorted(dkeys)))
            if agg_processed_sig.get(agg_mod) == sig:
                continue
            agg_processed_sig[agg_mod] = sig
            agg_path = module_path(agg_mod)
            agg_text = read(agg_path)
            if agg_text is None:
                continue
            files[agg_path] = agg_text
            extra_mods, sym_hashes = _trace_aggregator_module(agg_text, agg_mod, req_syms, dkeys)
            if sym_hashes:
                source_symbols[agg_path] = sym_hashes
            else:
                source_symbols.pop(agg_path, None)
            for imp in sorted(extra_mods):
                if module_path(imp) not in files:
                    todo.append(imp)

    if module_path(plugin_mod) not in files:
        raise ExpertError(f"no plugin {plugin}")
    return files, source_symbols


def source_files(plugin: str, read, *, scoped: bool = True, task: str | None = None) -> dict[str, str]:
    """{path: text} of the plugin module and every scripts.* module it reaches through imports."""
    files, _ = _collect_sources(plugin, read, scoped=scoped, task=task)
    return files


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(plugin: str, read, *, scoped: bool = True, task: str | None = None) -> dict[str, str]:
    return {path: digest(text) for path, text in sorted(source_files(plugin, read, scoped=scoped, task=task).items())}


def scoped_fingerprint(
    plugin: str, read, *, task: str | None = None
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Return `(sources, source_symbols)` using symbol-scoped tracing for aggregator modules."""
    files, sym_map = _collect_sources(plugin, read, scoped=True, task=task)
    sources = {path: digest(text) for path, text in sorted(files.items())}
    return sources, sym_map


def constant(plugin: str, name: str, read) -> Any:
    """A module-level string constant of the plugin (ACCEPTANCE), following `from module import NAME`."""
    module = f"{PLUGINS}.{plugin}"
    for _ in range(5):
        tree = ast.parse(read(module_path(module)) or "")
        nxt = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                if isinstance(node.value, ast.Constant):
                    return node.value.value
            if isinstance(node, ast.ImportFrom) and any(a.name == name for a in node.names):
                nxt = node.module
        if not nxt:
            return None
        module = nxt
    return None


def load(path: Path = MANIFEST) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else {"experts": {}}


def versions(task: str, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return (manifest or load()).get("experts", {}).get(task, [])


def release_stream_key(task: str, plugin: str, embodiment: str | None = None) -> str:
    """Canonical key for an independent release stream in `experts.json['releases']`."""
    emb = (embodiment or "").strip()
    return f"{task}/{plugin}:{emb}" if emb else f"{task}/{plugin}"


def format_release_id(task: str, plugin: str, version: str, embodiment: str | None = None) -> str:
    return f"{release_stream_key(task, plugin, embodiment)}@{version}"


def parse_ref(ref: str) -> dict[str, str | None]:
    """Parse an `expert_ref` string into `{task, plugin, embodiment, version}`."""
    s = str(ref or "").strip()
    m = EXPERT_REF_RE.fullmatch(s)
    if not m:
        raise ExpertError(
            f"invalid expert_ref {ref!r} (expected <task>@v<n>, <task>/<plugin>@v<n>, or <task>/<plugin>:<emb>@v<n>)"
        )
    return {
        "task": m.group("task"),
        "plugin": m.group("plugin"),
        "embodiment": m.group("embodiment"),
        "version": m.group("version"),
    }


def infer_embodiment_for_expert(plugin: str = "", env_cfg: str = "", explicit: str | None = None) -> str:
    """Infer canonical embodiment id (matching `sim_datasets.infer_embodiment` conventions)."""
    if explicit and str(explicit).strip():
        return str(explicit).strip().lower()
    hay = f"{plugin} {env_cfg}".lower()
    if "sharpa_wave_w01_se" in hay or "w01_se" in hay:
        return "g1d_sharpa_wave_w01_se"
    if "sharpa" in hay:
        return "g1d_sharpa_wave"
    if "wuji_hand2_2" in hay or "wuji2_2" in hay or "wuji22" in hay:
        return "g1d_wuji_hand2_2_with_glove" if "glove" in hay else "g1d_wuji_hand2_2"
    if "wuji" in hay:
        return "g1d_wuji_hand2_1_with_glove" if "glove" in hay else "g1d_wuji_hand2_1"
    if "inspire" in hay:
        return "g1d_inspire_rh56dftp"
    if "aurora_lite" in hay:
        return "g1d_aurora_lite_ws"
    if "aurora_upper" in hay:
        return "g1d_aurora_upper"
    if "x5" in hay:
        return "x5"
    return "g1d"


def releases(
    task: str | None = None,
    plugin: str | None = None,
    embodiment: str | None = None,
    manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """List immutable Expert Releases matching optional `(task, plugin, embodiment)` filters."""
    m = manifest if manifest is not None else load()
    out: list[dict[str, Any]] = []
    for stream_key, items in sorted((m.get("releases") or {}).items()):
        if not isinstance(items, list):
            continue
        for e in items:
            if not isinstance(e, dict):
                continue
            if task and e.get("task") != task:
                continue
            if plugin and e.get("plugin") != plugin:
                continue
            if embodiment and e.get("embodiment") != embodiment:
                continue
            out.append(e)
    return out


def known_expert_refs(manifest: dict[str, Any] | None = None) -> set[str]:
    """Return every valid expert reference in `manifest` (both legacy `<task>@v<n>` and immutable `release_id`s)."""
    m = manifest if manifest is not None else load()
    known: set[str] = set()
    for task, entries in (m.get("experts") or {}).items():
        if isinstance(entries, list):
            for e in entries:
                if isinstance(e, dict) and e.get("version"):
                    known.add(f"{task}@{e['version']}")
    for _stream, entries in (m.get("releases") or {}).items():
        if isinstance(entries, list):
            for e in entries:
                if not isinstance(e, dict) or not e.get("version"):
                    continue
                if e.get("release_id"):
                    known.add(str(e["release_id"]))
                if e.get("task") and e.get("plugin"):
                    known.add(format_release_id(e["task"], e["plugin"], e["version"]))
                    if e.get("embodiment"):
                        known.add(format_release_id(e["task"], e["plugin"], e["version"], e["embodiment"]))
    return known


def resolve_ref(ref: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve any `expert_ref` (`<task>/<plugin>:<emb>@v<n>`, `<task>/<plugin>@v<n>`, or `<task>@v<n>`)."""
    m = manifest if manifest is not None else load()
    parsed = parse_ref(ref)
    task = parsed["task"]
    plugin = parsed["plugin"]
    embodiment = parsed["embodiment"]
    version = parsed["version"]
    assert task and version

    rel_map = m.get("releases") or {}
    if plugin:
        # 1. Exact stream match first
        exact_key = release_stream_key(task, plugin, embodiment)
        for e in rel_map.get(exact_key, []):
            if e.get("version") == version:
                return e
        # 2. If embodiment omitted, match unique release across embodiments for (task, plugin)
        if not embodiment:
            matches = [e for e in releases(task=task, plugin=plugin, manifest=m) if e.get("version") == version]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                choices = ", ".join(sorted(e.get("release_id", "") for e in matches))
                raise ExpertError(f"ambiguous expert_ref {ref!r}; specify embodiment ({choices})")
        # 3. Fallback: legacy entry in experts[task] with matching plugin & version
        for e in versions(task, m):
            if e.get("version") == version and e.get("plugin") == plugin:
                return e
        raise ExpertError(f"unknown expert release {ref!r}")

    # Legacy `<task>@v<n>` lookup: check experts[task] first, then unique release if task has one stream
    for e in versions(task, m):
        if e.get("version") == version:
            return e
    matches = [e for e in releases(task=task, manifest=m) if e.get("version") == version]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        choices = ", ".join(sorted(e.get("release_id", "") for e in matches))
        raise ExpertError(f"ambiguous expert_ref {ref!r}; specify plugin ({choices})")
    raise ExpertError(f"{task} has no expert {version}")


def resolve(
    task: str,
    version: str | None = None,
    plugin: str | None = None,
    manifest: dict[str, Any] | None = None,
    embodiment: str | None = None,
) -> dict[str, Any] | None:
    """The version entry collect.py runs: `version` (either `vN` or full `expert_ref`) or newest version.
    None when the task has no registered version and none was asked for."""
    m = manifest if manifest is not None else load()
    if version and "@" in version:
        entry = resolve_ref(version, manifest=m)
        if entry.get("task") and entry["task"] != task:
            raise ExpertError(f"expert_ref {version!r} is for task {entry['task']}, not {task}")
        if plugin and entry["plugin"] != plugin:
            raise ExpertError(f"expert_ref {version!r} is plugin {entry['plugin']}, not {plugin}")
        return entry

    # Check immutable releases when plugin or embodiment matches a dedicated release stream
    rel_matches = releases(task=task, plugin=plugin, embodiment=embodiment, manifest=m)
    if version:
        # Legacy experts[task] checked first when embodiment is not specified (preserves historical vN meaning)
        entries = versions(task, m)
        found = [e for e in entries if e["version"] == version]
        if found and not embodiment:
            entry = found[0]
            if plugin and entry["plugin"] != plugin:
                # Check if a per-plugin release exists with this version
                rel_found = [e for e in rel_matches if e.get("version") == version]
                if rel_found:
                    return rel_found[-1]
                raise ExpertError(f"{task} {version} is plugin {entry['plugin']}, not {plugin}")
            return entry
        rel_found = [e for e in rel_matches if e.get("version") == version]
        if rel_found:
            if len(rel_found) > 1:
                choices = ", ".join(sorted(e.get("release_id", "") for e in rel_found))
                raise ExpertError(f"ambiguous {task} {version}; pass full expert_ref ({choices})")
            return rel_found[0]
        known = (
            ", ".join(e["version"] for e in entries)
            or ", ".join(e.get("release_id", "") for e in rel_matches)
            or "none"
        )
        raise ExpertError(f"{task} has no expert {version} (registered: {known})")

    # No explicit version: prefer newest matching immutable release if plugin/embodiment matches, else newest legacy
    rel_with_src = [e for e in rel_matches if e.get("sources")]
    if rel_with_src and (plugin or embodiment):
        return rel_with_src[-1]
    entries = [e for e in versions(task, m) if e["plugin"] == (plugin or e["plugin"]) and e.get("sources")]
    if entries:
        return entries[-1]
    return rel_with_src[-1] if rel_with_src else None


def drift(entry: dict[str, Any], read=None, *, task: str | None = None) -> list[str]:
    """Source files whose code differs from the version's: changed, added (imported now) or gone.

    For entries with `source_symbols` (immutable releases using symbol-scoped tracing), aggregator modules such as
    `scripts/g1d/scripted_demo.py` are compared by their reachable symbols' AST hashes instead of whole-file sha256,
    preventing false drift when unrelated tasks or `scripts/objects/*` modules change.
    """
    read = read or reader()
    then = entry.get("sources") or {}
    then_syms = entry.get("source_symbols") or {}
    task_hint = task or entry.get("task")

    if then_syms:
        now, now_syms = scoped_fingerprint(entry["plugin"], read, task=task_hint)
        changed: list[str] = []
        for p in sorted(set(now) | set(then)):
            if p in then_syms or p in now_syms:
                if now_syms.get(p) != then_syms.get(p):
                    changed.append(p)
            elif now.get(p) != then.get(p):
                changed.append(p)
        return changed

    # Legacy entries recorded before symbol-scoping may contain full aggregator transitive closure; detect and match.
    agg_paths = {module_path(m) for m in AGGREGATOR_MODULES}
    use_scoped = not (agg_paths & set(then))
    now = fingerprint(entry["plugin"], read, scoped=use_scoped, task=task_hint)
    return sorted(p for p in set(now) | set(then) if now.get(p) != then.get(p))


def record(
    task: str,
    version: str | None = None,
    plugin: str | None = None,
    manifest: dict[str, Any] | None = None,
    read=None,
    embodiment: str | None = None,
) -> dict[str, Any] | None:
    """What collect.py writes into each episode's quality sidecar as `expert`, after checking the code."""
    entry = resolve(task, version, plugin, manifest, embodiment=embodiment)
    if entry is None:
        return None
    if not entry.get("sources"):
        raise ExpertError(f"{task} {entry['version']} has no recorded sources (its commit is not available)")
    changed = drift(entry, read, task=task)
    if version and changed:
        ref_label = entry.get("release_id") or f"{task} {entry['version']}"
        mat_flag = (
            f"--ref {entry['release_id']}" if entry.get("release_id") else f"--task {task} --version {entry['version']}"
        )
        raise ExpertError(
            f"the code is not {ref_label}: {', '.join(changed)} differ; write its sources into the run dir "
            f"(experts.py materialize {mat_flag} --root <run dir>) or register a new version"
        )
    out = dict(task=task, version=entry["version"], plugin=entry["plugin"], commit=entry["commit"], drift=changed)
    if entry.get("release_id"):
        out["release_id"] = entry["release_id"]
    if entry.get("embodiment"):
        out["embodiment"] = entry["embodiment"]
    return out


def evaluate_gate_metrics(
    *,
    task: str,
    plugin: str,
    env_cfg: str | None,
    gate_metrics: dict[str, Any] | None,
    min_success_rate: float = 0.5,
    max_replay_err: float | None = 0.05,
    require_twitch_zero: bool = True,
    twitch_waiver: bool = False,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Validate expert admission exam metrics (success rate, early abort, dexhand_policy, replay, twitch).

    Returns `(passed, normalized_metrics, errors)`.
    """
    errors: list[str] = []
    gm = dict(gate_metrics or {})

    # 1. Automated dexhand_policy check (binding for dexterous-hand env_cfgs)
    dex_info: dict[str, Any] = {"status": "na", "hand_key": None, "mode": "optimized"}
    if env_cfg:
        try:
            sys.path.insert(0, str(ROOT))
            from scripts.datagen import dexhand_policy

            decision = dexhand_policy.evaluate(task=task, plugin=plugin, env_cfg=env_cfg)
            if decision.ok:
                dex_info = {
                    "status": "pass" if decision.hand else "na",
                    "hand_key": decision.hand,
                    "mode": decision.expert_mode,
                    "plugin_class": decision.status,
                    **({"warnings": list(decision.warnings)} if decision.warnings else {}),
                }
            else:
                dex_info = {
                    "status": "fail",
                    "hand_key": decision.hand,
                    "mode": decision.expert_mode,
                    "plugin_class": decision.status,
                    "error": decision.error,
                }
                errors.append(f"dexhand_policy failed: {decision.error}")
        except Exception as exc:
            dex_info = {"status": "fail", "error": str(exc)}
            errors.append(f"dexhand_policy failed: {exc}")

    # 2. Fixed layout set & success rate
    layout_set = str(gm.get("layout_set") or "").strip()
    attempts = gm.get("attempts")
    accepted = gm.get("accepted")
    sr = gm.get("success_rate")
    if attempts is not None and accepted is not None:
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts <= 0:
            errors.append(f"gate_metrics.attempts must be a positive int (got {attempts!r})")
        elif not isinstance(accepted, int) or isinstance(accepted, bool) or not (0 <= accepted <= attempts):
            errors.append(f"gate_metrics.accepted must be in 0..{attempts} (got {accepted!r})")
        else:
            computed_sr = round(accepted / attempts, 4)
            sr = computed_sr if sr is None else float(sr)
    if sr is None:
        errors.append("gate_metrics.success_rate (or attempts+accepted) is required")
    else:
        sr = float(sr)
        if not (0.0 <= sr <= 1.0):
            errors.append(f"gate_metrics.success_rate must be in [0, 1] (got {sr!r})")
        elif sr < float(min_success_rate):
            errors.append(f"success_rate {sr:.3f} < min_success_rate {float(min_success_rate):.3f}")

    if not layout_set:
        errors.append("gate_metrics.layout_set is required (name the fixed layout set / seed range)")

    # 3. Early-abort attribution (optional dict {reason: count})
    early_abort = gm.get("early_abort_reasons")
    if early_abort is None:
        early_abort = {}
    elif not isinstance(early_abort, dict):
        errors.append("gate_metrics.early_abort_reasons must be a {reason: count} mapping")
        early_abort = {}

    # 4. Open-loop replay deviation check
    replay_max_err = gm.get("replay_max_err")
    if replay_max_err is not None:
        try:
            replay_max_err = float(replay_max_err)
            if replay_max_err < 0:
                errors.append(f"gate_metrics.replay_max_err must be >= 0 (got {replay_max_err})")
            elif max_replay_err is not None and replay_max_err > float(max_replay_err):
                errors.append(f"replay_max_err {replay_max_err:.4f} > max_replay_err {float(max_replay_err):.4f}")
        except (TypeError, ValueError):
            errors.append(f"gate_metrics.replay_max_err must be numeric (got {replay_max_err!r})")
    replay_pass_rate = gm.get("replay_pass_rate")
    if replay_pass_rate is not None:
        try:
            replay_pass_rate = float(replay_pass_rate)
            if not (0.0 <= replay_pass_rate <= 1.0):
                errors.append(f"gate_metrics.replay_pass_rate must be in [0, 1] (got {replay_pass_rate})")
        except (TypeError, ValueError):
            errors.append(f"gate_metrics.replay_pass_rate must be numeric (got {replay_pass_rate!r})")

    # 5. Motion twitch check
    twitch_flagged = gm.get("twitch_flagged")
    if twitch_flagged is not None:
        if isinstance(twitch_flagged, bool) or not isinstance(twitch_flagged, int) or twitch_flagged < 0:
            errors.append(f"gate_metrics.twitch_flagged must be a non-negative int (got {twitch_flagged!r})")
        elif require_twitch_zero and not twitch_waiver and twitch_flagged > 0:
            errors.append(f"twitch_flagged={twitch_flagged} > 0 (fix expert twitching or pass --twitch-waiver)")

    passed = not errors
    normalized: dict[str, Any] = {
        "layout_set": layout_set,
        **({"attempts": attempts} if attempts is not None else {}),
        **({"accepted": accepted} if accepted is not None else {}),
        **({"success_rate": round(float(sr), 4)} if sr is not None else {}),
        "early_abort_reasons": early_abort,
        "dexhand_policy": dex_info,
        **({"replay_max_err": replay_max_err} if replay_max_err is not None else {}),
        **({"replay_pass_rate": replay_pass_rate} if replay_pass_rate is not None else {}),
        **({"twitch_flagged": twitch_flagged} if twitch_flagged is not None else {}),
        **({"twitch_waiver": True} if twitch_waiver else {}),
        "passed": passed,
        **({"errors": errors} if errors else {}),
    }
    return passed, normalized, errors


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def add(
    manifest: dict[str, Any], task: str, plugin: str, commit: str, summary: str, today=None, read=None
) -> dict[str, Any]:
    """Append the next legacy version of the task: the plugin's sources at `commit` (a full sha)."""
    entries = manifest.setdefault("experts", {}).setdefault(task, [])
    read = read or reader(commit)
    sources, source_symbols = scoped_fingerprint(plugin, read, task=task)
    if entries and entries[-1]["plugin"] == plugin and entries[-1].get("sources") == sources:
        raise ExpertError(f"{task} {entries[-1]['version']} already has this code")
    entry: dict[str, Any] = dict(
        version=f"v{len(entries) + 1}",
        plugin=plugin,
        acceptance=constant(plugin, "ACCEPTANCE", read),
        commit=commit,
        created=today or date.today().isoformat(),
        summary=summary,
        sources=sources,
    )
    if source_symbols:
        entry["source_symbols"] = source_symbols
    entries.append(entry)
    return entry


def release(
    manifest: dict[str, Any],
    *,
    task: str,
    plugin: str,
    commit: str,
    summary: str,
    env_cfg: str = "",
    embodiment: str | None = None,
    asset_library_release: int | str | None = None,
    robot_overlay: str = "",
    asset_needs: str = "",
    asset_needs_sha256: str = "",
    code_bundle: str = "",
    code_bundle_sha256: str = "",
    affordance_tar: str = "",
    extra_args: list[str] | None = None,
    gate_metrics: dict[str, Any] | None = None,
    min_success_rate: float = 0.5,
    max_replay_err: float | None = 0.05,
    twitch_waiver: bool = False,
    allow_unverified: bool = False,
    today: str | None = None,
    read=None,
) -> dict[str, Any]:
    """Create and append an immutable Expert Release for `(task, plugin, embodiment)`."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", str(commit or "")):
        raise ExpertError(f"commit must be a 40-char git SHA (got {commit!r})")
    if not str(summary or "").strip():
        raise ExpertError("summary is required")

    emb = infer_embodiment_for_expert(plugin=plugin, env_cfg=env_cfg, explicit=embodiment)
    read = read or reader(commit)
    sources, source_symbols = scoped_fingerprint(plugin, read, task=task)

    # Validate admission gate metrics (unless explicitly bypassed for legacy backfill)
    passed, norm_gate, gate_errors = evaluate_gate_metrics(
        task=task,
        plugin=plugin,
        env_cfg=env_cfg,
        gate_metrics=gate_metrics,
        min_success_rate=min_success_rate,
        max_replay_err=max_replay_err,
        twitch_waiver=twitch_waiver,
    )
    if not passed and not allow_unverified:
        raise ExpertError("admission gate failed: " + "; ".join(gate_errors))
    if not passed and allow_unverified:
        norm_gate["unverified_override"] = True

    stream_key = release_stream_key(task, plugin, emb)
    rel_map = manifest.setdefault("releases", {})
    stream = rel_map.setdefault(stream_key, [])

    # Deduplicate immutable releases on effective code + runtime pin (using symbol-scoped digests for aggregators)
    if stream:
        prev = stream[-1]
        prev_syms = prev.get("source_symbols") or {}
        scoped_paths = set(prev_syms) | set(source_symbols)
        prev_non_agg = {p: h for p, h in (prev.get("sources") or {}).items() if p not in scoped_paths}
        now_non_agg = {p: h for p, h in sources.items() if p not in scoped_paths}
        same_code = (
            prev_non_agg == now_non_agg
            and prev_syms == source_symbols
            and (prev.get("env_cfg") or "") == (env_cfg or "")
            and prev.get("asset_library_release") == asset_library_release
            and (prev.get("robot_overlay") or "") == (robot_overlay or "")
            and (prev.get("code_bundle_sha256") or "") == (code_bundle_sha256 or "")
        )
        if same_code:
            raise ExpertError(f"{prev.get('release_id', stream_key)} already has this exact release state")

    version = f"v{len(stream) + 1}"
    release_id = format_release_id(task, plugin, version, emb)
    entry: dict[str, Any] = {
        "release_id": release_id,
        "version": version,
        "task": task,
        "plugin": plugin,
        "embodiment": emb,
        "env_cfg": env_cfg or "",
        "acceptance": constant(plugin, "ACCEPTANCE", read),
        "commit": commit,
        "created": today or date.today().isoformat(),
        "summary": summary.strip(),
        "asset_library_release": asset_library_release,
        "robot_overlay": robot_overlay or "",
        "asset_needs": asset_needs or "",
        **({"asset_needs_sha256": asset_needs_sha256} if asset_needs_sha256 else {}),
        "code_bundle": code_bundle or "",
        **({"code_bundle_sha256": code_bundle_sha256} if code_bundle_sha256 else {}),
        **({"affordance_tar": affordance_tar} if affordance_tar else {}),
        **({"extra_args": list(extra_args)} if extra_args else {}),
        "gate_metrics": norm_gate,
        "sources": sources,
    }
    if source_symbols:
        entry["source_symbols"] = source_symbols
    stream.append(entry)
    return entry


def materialize(entry: dict[str, Any], root: Path, *, read=None) -> list[str]:
    """Write the version's source files, as at its commit, under `root` (a run dir); returns the paths written."""
    read = read or reader(entry["commit"])
    root = Path(root)
    use_scoped = bool(entry.get("source_symbols")) or not (
        {module_path(m) for m in AGGREGATOR_MODULES} & set(entry.get("sources") or {})
    )
    files = source_files(entry["plugin"], read, scoped=use_scoped, task=entry.get("task"))
    if {p: digest(t) for p, t in files.items()} != entry["sources"]:
        raise ExpertError(
            f"{entry['commit']} does not hold the recorded sources of {entry.get('release_id') or entry['version']}"
        )
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    return sorted(files)


def save(manifest: dict[str, Any], path: Path = MANIFEST) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="path to experts.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="list registered experts / immutable releases")
    p_list.add_argument("--task")
    p_list.add_argument("--plugin")
    p_list.add_argument("--embodiment")
    p_list.add_argument("--releases", action="store_true", help="only list immutable releases")
    p_list.add_argument("--json", action="store_true")

    p_st = sub.add_parser("status", help="show code drift against newest versions / releases")
    p_st.add_argument("--releases", action="store_true", help="check immutable releases instead of legacy experts")

    p_ins = sub.add_parser("inspect", help="inspect one expert release or legacy version")
    p_ins.add_argument("ref", help="expert_ref (<task>/<plugin>:<emb>@v<n>, <task>/<plugin>@v<n>, or <task>@v<n>)")
    p_ins.add_argument("--json", action="store_true")

    p_chk = sub.add_parser("check-gate", help="run admission gate check on candidate expert metrics")
    p_chk.add_argument("--task", required=True)
    p_chk.add_argument("--plugin", required=True)
    p_chk.add_argument("--env-cfg", required=True)
    p_chk.add_argument("--gate-json", type=Path, required=True)
    p_chk.add_argument("--min-success-rate", type=float, default=0.5)
    p_chk.add_argument("--max-replay-err", type=float, default=0.05)
    p_chk.add_argument("--twitch-waiver", action="store_true")

    p_rel = sub.add_parser("release", help="publish an immutable per-(task, plugin, embodiment) Expert Release")
    p_rel.add_argument("--task", required=True)
    p_rel.add_argument("--plugin", help="default: task")
    p_rel.add_argument("--env-cfg", required=True)
    p_rel.add_argument("--embodiment", help="canonical embodiment id (inferred if omitted)")
    p_rel.add_argument("--commit", default="HEAD", help="git commit SHA (default HEAD, clean tree)")
    p_rel.add_argument("--summary", required=True)
    p_rel.add_argument("--asset-release", dest="asset_library_release", help="Asset Library Revision (e.g. 169)")
    p_rel.add_argument("--robot-overlay", default="", help="ofw-embodiment revision (e.g. wuji_hand@r0005)")
    p_rel.add_argument("--asset-needs", default="", help="path to needs.txt")
    p_rel.add_argument("--code-bundle", default="", help="path/URI to immutable code tarball")
    p_rel.add_argument("--affordance-tar", default="", help="path to affordance tar")
    p_rel.add_argument("--extra-arg", action="append", default=[], help="repeatable run_batch extra_args")
    p_rel.add_argument("--gate-json", type=Path, help="JSON file with admission exam metrics")
    p_rel.add_argument("--layout-set", default="", help="inline layout_set name (if not using --gate-json)")
    p_rel.add_argument("--attempts", type=int, default=None)
    p_rel.add_argument("--accepted", type=int, default=None)
    p_rel.add_argument("--success-rate", type=float, default=None)
    p_rel.add_argument("--replay-max-err", type=float, default=None)
    p_rel.add_argument("--twitch-flagged", type=int, default=None)
    p_rel.add_argument("--min-success-rate", type=float, default=0.5)
    p_rel.add_argument("--max-replay-err", type=float, default=0.05)
    p_rel.add_argument("--twitch-waiver", action="store_true")
    p_rel.add_argument("--allow-unverified", action="store_true", help="allow release without passing gate metrics")

    p_add = sub.add_parser("add", help="append a legacy per-task expert version")
    p_add.add_argument("--task", required=True)
    p_add.add_argument("--plugin", help="default: the task's plugin")
    p_add.add_argument("--commit", default="HEAD", help="a commit whose code this version is (default HEAD, clean)")
    p_add.add_argument("--summary", required=True, help="what this version changes, for people choosing one")

    p_mat = sub.add_parser("materialize", help="write recorded expert sources into a run dir")
    p_mat.add_argument("--ref", help="full expert_ref")
    p_mat.add_argument("--task")
    p_mat.add_argument("--version")
    p_mat.add_argument("--root", type=Path, required=True, help="the run dir (never this checkout)")

    args = parser.parse_args(argv)
    manifest = load(args.manifest)
    try:
        if args.cmd == "list":
            rels = releases(task=args.task, plugin=args.plugin, embodiment=args.embodiment, manifest=manifest)
            if args.json:
                payload = {"releases": rels}
                if not args.releases:
                    payload["experts"] = {
                        t: es for t, es in sorted((manifest.get("experts") or {}).items()) if args.task in (None, t)
                    }
                print(json.dumps(payload, indent=2, ensure_ascii=False))
                return 0
            if not args.releases:
                for task, entries in sorted((manifest.get("experts") or {}).items()):
                    if args.task in (None, task):
                        for e in entries:
                            if args.plugin and e.get("plugin") != args.plugin:
                                continue
                            print(
                                f"{task} {e['version']} {e['plugin']} {e['acceptance']} "
                                f"{e['commit'][:9]} {e['summary']}"
                            )
            for e in rels:
                gm = e.get("gate_metrics") or {}
                sr = f"sr={gm['success_rate']:.2%}" if isinstance(gm.get("success_rate"), (int, float)) else "sr=-"
                print(
                    f"[release] {e['release_id']} env={e.get('env_cfg') or '-'} {e['commit'][:9]} {sr} {e['summary']}"
                )
        elif args.cmd == "status":
            if args.releases:
                for stream_key, items in sorted((manifest.get("releases") or {}).items()):
                    if not items:
                        continue
                    entry = items[-1]
                    changed = drift(entry)
                    print(
                        f"{entry.get('release_id', stream_key)}: {'same code' if not changed else ', '.join(changed)}"
                    )
            else:
                for task in sorted(manifest.get("experts") or {}):
                    entry = resolve(task, manifest=manifest)
                    changed = drift(entry) if entry else ["(no version with sources)"]
                    print(
                        f"{task} {entry['version'] if entry else '-'}: "
                        f"{'same code' if not changed else ', '.join(changed)}"
                    )
        elif args.cmd == "inspect":
            entry = resolve_ref(args.ref, manifest=manifest)
            if args.json:
                print(json.dumps(entry, indent=2, ensure_ascii=False))
            else:
                print(f"ref:        {entry.get('release_id') or entry.get('version')}")
                print(f"plugin:     {entry.get('plugin')}")
                if entry.get("embodiment"):
                    print(f"embodiment: {entry['embodiment']}")
                if entry.get("env_cfg"):
                    print(f"env_cfg:    {entry['env_cfg']}")
                print(f"commit:     {entry.get('commit')}")
                if entry.get("code_bundle"):
                    print(f"code:       {entry['code_bundle']}")
                if entry.get("asset_needs"):
                    print(f"needs:      {entry['asset_needs']}")
                if entry.get("gate_metrics"):
                    print(f"gate:       {json.dumps(entry['gate_metrics'], ensure_ascii=False)}")
                print(f"sources:    {len(entry.get('sources') or {})} file(s)")
                print(f"summary:    {entry.get('summary')}")
        elif args.cmd == "check-gate":
            gm = json.loads(args.gate_json.read_text(encoding="utf-8"))
            passed, norm, errs = evaluate_gate_metrics(
                task=args.task,
                plugin=args.plugin,
                env_cfg=args.env_cfg,
                gate_metrics=gm,
                min_success_rate=args.min_success_rate,
                max_replay_err=args.max_replay_err,
                twitch_waiver=args.twitch_waiver,
            )
            print(json.dumps(norm, indent=2, ensure_ascii=False))
            return 0 if passed else 1
        elif args.cmd == "release":
            if args.commit == "HEAD" and git("status", "--porcelain", "--untracked-files=no"):
                raise ExpertError("commit the expert first: an immutable release must point to a clean git commit")
            gm: dict[str, Any] = json.loads(args.gate_json.read_text(encoding="utf-8")) if args.gate_json else {}
            if args.layout_set:
                gm["layout_set"] = args.layout_set
            if args.attempts is not None:
                gm["attempts"] = args.attempts
            if args.accepted is not None:
                gm["accepted"] = args.accepted
            if args.success_rate is not None:
                gm["success_rate"] = args.success_rate
            if args.replay_max_err is not None:
                gm["replay_max_err"] = args.replay_max_err
            if args.twitch_flagged is not None:
                gm["twitch_flagged"] = args.twitch_flagged
            asset_rel: int | str | None = args.asset_library_release
            if isinstance(asset_rel, str) and asset_rel.lstrip("#").isdigit():
                asset_rel = int(asset_rel.lstrip("#"))
            needs_sha = (
                file_sha256(Path(args.asset_needs)) if args.asset_needs and Path(args.asset_needs).is_file() else ""
            )
            bundle_sha = (
                file_sha256(Path(args.code_bundle)) if args.code_bundle and Path(args.code_bundle).is_file() else ""
            )
            entry = release(
                manifest,
                task=args.task,
                plugin=args.plugin or args.task,
                commit=git("rev-parse", args.commit),
                summary=args.summary,
                env_cfg=args.env_cfg,
                embodiment=args.embodiment,
                asset_library_release=asset_rel,
                robot_overlay=args.robot_overlay,
                asset_needs=args.asset_needs,
                asset_needs_sha256=needs_sha,
                code_bundle=args.code_bundle,
                code_bundle_sha256=bundle_sha,
                affordance_tar=args.affordance_tar,
                extra_args=args.extra_arg or None,
                gate_metrics=gm,
                min_success_rate=args.min_success_rate,
                max_replay_err=args.max_replay_err,
                twitch_waiver=args.twitch_waiver,
                allow_unverified=args.allow_unverified,
            )
            save(manifest, args.manifest)
            print(
                f"{entry['release_id']}: {len(entry['sources'])} source files at {entry['commit'][:9]} "
                f"(gate={'PASS' if entry['gate_metrics'].get('passed') else 'UNVERIFIED'})"
            )
        elif args.cmd == "add":
            if args.commit == "HEAD" and git("status", "--porcelain", "--untracked-files=no"):
                raise ExpertError("commit the expert first: a version is code at a commit")
            entry = add(manifest, args.task, args.plugin or args.task, git("rev-parse", args.commit), args.summary)
            save(manifest, args.manifest)
            print(f"{args.task} {entry['version']}: {len(entry['sources'])} source files at {entry['commit'][:9]}")
        else:
            if Path(args.root).resolve() == ROOT:
                raise ExpertError("materialize into a run dir, not this checkout")
            if args.ref:
                entry = resolve_ref(args.ref, manifest=manifest)
            elif args.task and args.version:
                entry = resolve(args.task, args.version, manifest=manifest)
            else:
                raise ExpertError("materialize requires --ref or (--task and --version)")
            assert entry is not None
            for path in materialize(entry, args.root):
                print(path)
    except ExpertError as err:
        sys.exit(str(err))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
