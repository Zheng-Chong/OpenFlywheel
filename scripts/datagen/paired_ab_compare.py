#!/usr/bin/env python3
"""Same-layout A/B comparison of two collection arms from their episode sidecars (stdlib only).

Each arm is a directory searched recursively for `episode_*.json` (a run_batch output, a filler `out` with unit
subdirectories, or copied sidecars). Episodes are paired by (task, layout_sha256), so both arms must have collected
the same candidate layouts, e.g. the same code with only `--motion-profile` (or one expert change) differing.

Per task and overall it reports, for each arm: recorded / accepted, the abort stage and code of the rejected
episodes (`stage_attribution`), episodes over real-robot limits (`motion.violations`) and flagged as twitchy
(`motion.twitch`), median accepted episode length, and the medians of the episodes' worst arm command speed /
acceleration / jerk. Pairs give both / A-only / B-only / neither counts and an exact two-sided McNemar p-value on
the discordant pairs (no significant drop when p is large or B-only >= A-only).

    python paired_ab_compare.py --a legacy=runs/legacy --b humanlike=runs/humanlike [--json report.json]
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys


def load_arm(root: Path) -> dict[tuple[str, str], dict]:
    """(task, layout key) -> episode sidecar for every episode JSON under root."""
    episodes = {}
    for path in sorted(root.rglob("episode_*.json")):
        try:
            ep = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        layout = ep.get("layout_sha256") or f"{path.parent.relative_to(root)}/{ep.get('layout_id')}"
        episodes[(str(ep.get("task") or "unknown"), layout)] = ep
    return episodes


def arm_peak(ep: dict, name: str) -> float | None:
    values = [m[name] for m in ((ep.get("motion") or {}).get("arms") or {}).values() if name in m]
    return max(values) if values else None


def median(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def outcome(ep: dict) -> str:
    if ep.get("accepted"):
        return "accepted"
    sa = ep.get("stage_attribution") or {}
    return f"{sa.get('abort_stage') or 'none'}:{sa.get('abort_code') or '-'}"


def mcnemar_p(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial test of the discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def arm_summary(episodes: list[dict]) -> dict:
    accepted = [e for e in episodes if e.get("accepted")]
    motion = [e.get("motion") or {} for e in episodes]
    return dict(
        recorded=len(episodes),
        accepted=len(accepted),
        accept_rate=round(len(accepted) / len(episodes), 4) if episodes else None,
        violation_episodes=sum(bool(m.get("violations")) for m in motion),
        twitch_episodes=sum(bool(m.get("twitch")) for m in motion),
        accepted_frames_median=median(e.get("frames") for e in accepted),
        cmd_speed_max_median=median(arm_peak(e, "cmd_speed_max") for e in episodes),
        cmd_acc_max_median=median(arm_peak(e, "cmd_acc_max") for e in episodes),
        cmd_jerk_max_median=median(arm_peak(e, "cmd_jerk_max") for e in episodes),
        outcomes=dict(Counter(outcome(e) for e in episodes).most_common()),
    )


def compare(a: dict, b: dict) -> dict:
    report = {}
    tasks = sorted({task for task, _ in a} | {task for task, _ in b})
    for task in [*tasks, "ALL"]:
        keys_a = {k for k in a if task in ("ALL", k[0])}
        keys_b = {k for k in b if task in ("ALL", k[0])}
        both = keys_a & keys_b
        pair = Counter((bool(a[k].get("accepted")), bool(b[k].get("accepted"))) for k in both)
        a_only, b_only = pair[(True, False)], pair[(False, True)]
        report[task] = dict(
            a=arm_summary([a[k] for k in keys_a]),
            b=arm_summary([b[k] for k in keys_b]),
            paired=dict(
                layouts=len(both),
                both=pair[(True, True)],
                a_only=a_only,
                b_only=b_only,
                neither=pair[(False, False)],
                mcnemar_p=round(mcnemar_p(a_only, b_only), 4),
            ),
        )
    return report


def print_report(report: dict, name_a: str, name_b: str) -> None:
    for task, row in report.items():
        print(f"\n===== {task} =====")
        for side, name in (("a", name_a), ("b", name_b)):
            s = row[side]
            rate = f"{100 * s['accept_rate']:.1f}%" if s["accept_rate"] is not None else "-"
            print(
                f"[{name}] recorded={s['recorded']} accepted={s['accepted']} ({rate}) "
                f"violation_eps={s['violation_episodes']} twitch_eps={s['twitch_episodes']} "
                f"frames_med(acc)={s['accepted_frames_median']} cmd_speed/acc/jerk_med="
                f"{s['cmd_speed_max_median']}/{s['cmd_acc_max_median']}/{s['cmd_jerk_max_median']}"
            )
            print(f"    outcome: {list(s['outcomes'].items())[:8]}")
        p = row["paired"]
        print(
            f"  paired layouts={p['layouts']} both={p['both']} {name_a}_only={p['a_only']} "
            f"{name_b}_only={p['b_only']} neither={p['neither']} mcnemar_p={p['mcnemar_p']}"
        )


def parse_arm(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {text!r}")
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=parse_arm, required=True, help="baseline arm NAME=DIR")
    parser.add_argument("--b", type=parse_arm, required=True, help="candidate arm NAME=DIR")
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args(argv)
    (name_a, dir_a), (name_b, dir_b) = args.a, args.b
    a, b = load_arm(dir_a), load_arm(dir_b)
    if not a or not b:
        print(f"no episode_*.json under {dir_a if not a else dir_b}", file=sys.stderr)
        return 2
    report = compare(a, b)
    print_report(report, name_a, name_b)
    if args.json:
        args.json.write_text(json.dumps(dict(a=name_a, b=name_b, tasks=report), indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
