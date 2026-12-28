"""Audit caption/colour changes in `object_names.json` and stage `description.json` patches.

Compares a baseline `object_names.json` against an updated `object_names.json`, validates the updated table against
`object_names.problems()`, and writes:
  - `<out>/summary.json`: machine-readable counts by asset group and staging status
  - `<out>/changes.jsonl`: one JSON line per modified/added object with before/after names
  - `<out>/report.md`: human-readable Markdown summary with before/after comparison tables
  - `<out>/submit_staging/Assets/Object/<namespace>/<oid>/description.json`: ready-to-review patch tree preserving
    existing fields (`uuid`, `caption`, `description`, `source`, ...) from `--assets-root` or `--descriptions-json`

Example:
    python3 scripts/objects/fix_captions_audit.py \
        --before /tmp/object_names_before.json \
        --after scripts/objects/object_names.json \
        --descriptions-json /tmp/dsw1_descriptions.json \
        --out /tmp/p0_1_caption_fix
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import object_names  # noqa: E402

XUHEMING_OIDS = frozenset(
    {
        "Articulation/brochure/00000",
        "Rigid/candy/00000",
        "Rigid/candy/00001",
        "Rigid/candy/00002",
        "Rigid/e14_lamp_socket/00000",
        "Rigid/e14_led_bulb/00000",
        "Rigid/e27_lamp_socket/00000",
        "Rigid/e27_led_bulb/00000",
        "Rigid/popcorn/00000",
        "Rigid/popcorn/00001",
        "Rigid/popcorn/00002",
        "Rigid/popcorn_bucket/00000",
        "Rigid/popcorn_scoop/00000",
    }
)
_ROBOCASA_LID_DESC_RE = re.compile(r"^(A RoboCasa kitchen object, )([a-z ]+?)(\s*\([^)]*_Lid\)\.?)$")


def namespace_for(oid: str, descriptions_map: dict[str, dict] | None = None) -> str:
    """Return the asset namespace folder under `Assets/Object/` (`RoboDojo` or `xuheming`)."""
    if descriptions_map and oid in descriptions_map and descriptions_map[oid].get("namespace"):
        return str(descriptions_map[oid]["namespace"])
    if oid in XUHEMING_OIDS:
        return "xuheming"
    return "RoboDojo"


def classify_bucket(oid: str, before: dict | None, after: dict) -> str:
    """Assign each changed/added object ID to a clear reporting bucket."""
    if before is None:
        return "xuheming_added" if oid in XUHEMING_OIDS else "other_added"
    if oid.startswith("Articulation/robocasa_"):
        return "robocasa_articulation"
    if oid.startswith("Rigid/robocasa_"):
        was_lid = (before.get("category") or {}).get("en") == "lid"
        now_lid = (after.get("category") or {}).get("en") == "lid"
        if now_lid and not was_lid:
            return "robocasa_rigid_lid"
        return "robocasa_rigid_colour"
    if oid.startswith("Articulation/partnet_"):
        return "partnet_mobility"
    if oid.startswith("Rigid/projectsim_"):
        return "projectsim_rigid"
    if oid.startswith("Rigid/usdcraft_network_switch/"):
        return "usdcraft_network_switch"
    return "other_modified"


def diff_tables(before_table: dict[str, dict], after_table: dict[str, dict]) -> list[dict]:
    """Return deterministic change records for all modified or added entries between two resolved tables."""
    changes: list[dict] = []
    for oid in sorted(after_table):
        after = after_table[oid]
        before = before_table.get(oid)
        if before == after:
            continue
        action = "added" if before is None else "modified"
        bucket = classify_bucket(oid, before, after)
        changed_fields: list[str] = []
        if before is not None:
            for key in ("category", "en", "zh"):
                if before.get(key) != after.get(key):
                    changed_fields.append(key)
        else:
            changed_fields = ["category", "en", "zh"]
        changes.append(
            {
                "oid": oid,
                "action": action,
                "bucket": bucket,
                "changed_fields": changed_fields,
                "before": before,
                "after": after,
            }
        )
    return changes


def build_patched_description(oid: str, names_entry: dict, base_desc: dict | None = None) -> dict:
    """Return an updated `description.json` dict preserving existing keys and applying `names_entry`."""
    data = copy.deepcopy(base_desc) if base_desc is not None else {}
    data["names"] = copy.deepcopy(names_entry)
    # Also fix RoboCasa *_Lid prose descriptions that omitted "lid".
    if oid.startswith("Rigid/robocasa_") and (names_entry.get("category") or {}).get("en") == "lid":
        desc_list = data.get("description")
        if isinstance(desc_list, list):
            new_list = []
            for line in desc_list:
                if isinstance(line, str) and " lid (" not in line.lower():
                    m = _ROBOCASA_LID_DESC_RE.match(line)
                    if m:
                        line = f"{m.group(1)}{m.group(2)} lid{m.group(3)}"
                new_list.append(line)
            data["description"] = new_list
    return data


def _find_base_description(
    oid: str,
    assets_roots: list[Path] | None,
    descriptions_map: dict[str, dict] | None,
) -> tuple[str, dict | None]:
    if descriptions_map and oid in descriptions_map:
        entry = descriptions_map[oid]
        if "description" in entry and isinstance(entry["description"], dict):
            return entry.get("namespace") or namespace_for(oid), entry["description"]
        return namespace_for(oid, descriptions_map), entry
    if assets_roots:
        for root in assets_roots:
            cand = Path(root) / oid / "description.json"
            if cand.is_file():
                ns = Path(root).name
                return ns, json.loads(cand.read_text(encoding="utf-8"))
    return namespace_for(oid), None


def _fmt_names_cell(entry: dict | None) -> str:
    if entry is None:
        return "*(missing)*"
    cat = f"{entry['category']['en']}/{entry['category']['zh']}"
    en = " / ".join(entry["en"])
    zh = " / ".join(entry["zh"])
    return f"`[{cat}]` {en} \\| {zh}"


def render_report(summary: dict, changes: list[dict], *, max_examples_per_bucket: int = 8) -> str:
    """Render a concise Markdown audit report with summary counts and before/after comparison tables."""
    lines = [
        "# P0-1 Caption & Colour Audit Fix Report",
        "",
        "## Summary",
        "",
        f"- **Total entries in `object_names.json`**: {summary['after_total']} "
        f"(before: {summary['before_total']}, +{summary['added']} added, {summary['modified']} modified)",
        f"- **`object_names.problems()` violations**: {summary['validation_problems']}",
        f"- **Staged `description.json` patches**: {summary['staged_files']} "
        f"(skipped already-matching `description.json`: {summary['skipped_already_matching']})",
        "",
        "| Bucket | Count |",
        "| :--- | ---: |",
    ]
    for bucket, count in sorted(summary["by_bucket"].items()):
        lines.append(f"| `{bucket}` | {count} |")
    lines.append("")

    # Group examples by bucket
    by_bucket: dict[str, list[dict]] = {}
    for ch in changes:
        by_bucket.setdefault(ch["bucket"], []).append(ch)

    # Highlight key showcase objects first
    showcase_ids = [
        "Rigid/robocasa_saucepan/00002",
        "Rigid/usdcraft_network_switch/00003",
        "Articulation/robocasa_toaster_oven/00001",
        "Articulation/robocasa_toaster_oven/00043",
        "Articulation/robocasa_stand_mixer/00006",
        "Articulation/robocasa_blender/00016",
        "Articulation/partnet_storagefurniture/00044",
        "Rigid/projectsim_angle_bracket_long/00000",
        "Rigid/projectsim_hw_bolt_iso4017_m10x1p5_l30_aluminum/00000",
        "Articulation/brochure/00000",
        "Rigid/e14_lamp_socket/00000",
    ]
    by_oid = {ch["oid"]: ch for ch in changes}
    lines += [
        "## Key Showcase Before/After Examples",
        "",
        "| Object ID | Bucket | Before | After |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for oid in showcase_ids:
        if oid in by_oid:
            ch = by_oid[oid]
            lines.append(
                f"| `{oid}` | `{ch['bucket']}` | {_fmt_names_cell(ch['before'])} | {_fmt_names_cell(ch['after'])} |"
            )
    lines.append("")

    for bucket in sorted(by_bucket):
        items = by_bucket[bucket]
        lines += [
            f"## Bucket: `{bucket}` ({len(items)} objects)",
            "",
            "| Object ID | Before | After |",
            "| :--- | :--- | :--- |",
        ]
        for ch in items[:max_examples_per_bucket]:
            lines.append(f"| `{ch['oid']}` | {_fmt_names_cell(ch['before'])} | {_fmt_names_cell(ch['after'])} |")
        if len(items) > max_examples_per_bucket:
            lines.append(f"| *... ({len(items) - max_examples_per_bucket} more in `changes.jsonl`)* | | |")
        lines.append("")

    return "\n".join(lines)


def generate_audit_bundle(
    before_table: dict[str, dict],
    after_table: dict[str, dict],
    out_dir: Path,
    *,
    assets_roots: list[Path] | None = None,
    descriptions_map: dict[str, dict] | None = None,
) -> dict:
    """Validate `after_table`, write audit reports, and stage updated `description.json` files."""
    problems = object_names.problems(after_table)
    if problems:
        raise ValueError(f"Updated object_names table has {len(problems)} problem(s): {problems[:5]}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_root = out_dir / "submit_staging"

    changes = diff_tables(before_table, after_table)
    bucket_counts = Counter(ch["bucket"] for ch in changes)
    staged_files: list[str] = []
    skipped_matching: list[str] = []

    for ch in changes:
        oid = ch["oid"]
        ns, base_desc = _find_base_description(oid, assets_roots, descriptions_map)
        patched = build_patched_description(oid, ch["after"], base_desc=base_desc)
        if base_desc is not None and patched == base_desc:
            skipped_matching.append(oid)
            continue
        dest = staging_root / "Assets" / "Object" / ns / oid / "description.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(patched, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
        staged_files.append(f"Assets/Object/{ns}/{oid}/description.json")

    summary = {
        "before_total": len(before_table),
        "after_total": len(after_table),
        "total_changes": len(changes),
        "modified": sum(1 for ch in changes if ch["action"] == "modified"),
        "added": sum(1 for ch in changes if ch["action"] == "added"),
        "validation_problems": len(problems),
        "by_bucket": dict(sorted(bucket_counts.items())),
        "staged_files": len(staged_files),
        "skipped_already_matching": len(skipped_matching),
        "skipped_oids": skipped_matching,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "changes.jsonl").open("w", encoding="utf-8") as fh:
        for ch in changes:
            fh.write(json.dumps(ch, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(render_report(summary, changes), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True, help="Baseline object_names.json path")
    parser.add_argument("--after", type=Path, default=object_names.TABLE, help="Updated object_names.json path")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for report + submit_staging/")
    parser.add_argument(
        "--assets-root",
        type=Path,
        action="append",
        default=None,
        help="Optional local object root(s) holding <oid>/description.json (repeatable)",
    )
    parser.add_argument(
        "--descriptions-json",
        type=Path,
        default=None,
        help="Optional JSON mapping oid -> {namespace, description} pre-fetched from an asset registry",
    )
    args = parser.parse_args(argv)

    before_table = object_names.load(args.before)
    after_table = object_names.load(args.after)
    descriptions_map = (
        json.loads(args.descriptions_json.read_text(encoding="utf-8")) if args.descriptions_json else None
    )
    summary = generate_audit_bundle(
        before_table,
        after_table,
        args.out,
        assets_roots=args.assets_root,
        descriptions_map=descriptions_map,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
