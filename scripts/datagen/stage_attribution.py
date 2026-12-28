#!/usr/bin/env python3
"""Offline per-stage funnel analyzer & A/B promotion gate for closed-loop dexterous experts.

Clean-room implementation of PyRUA-Dex (arXiv:2611.33144, §3.1 Eq. 2–3 & §3.4)
factorized stage attribution:

    SR(pi) = s(pi) * prod_{k=1}^K r_k(pi),
    r_k(pi) = E[rho_k] / E[rho_{k-1}]  (with 0/0 := 0),
    partial log SR / partial r_k = 1 / r_k.

Pure-CPU; reads ``quality.json`` sidecars, ``StageRunSummary`` dicts, or ``.jsonl``
stage logs and outputs JSON + Markdown bottleneck attribution reports.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import glob
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeStageRecord:
    """Normalized per-episode stage trace for funnel attribution."""

    episode_id: str
    task: str
    hand_name: str
    accepted: bool
    stages_ordered: tuple[str, ...]
    outcomes: dict[str, dict[str, Any]]
    steps_used: int
    step_budget: int
    retries: int = 0
    abort_reason: str | None = None


@dataclass(frozen=True)
class StageFunnelRow:
    """Per-stage conditional success, leverage, failure histogram, and budget diagnostics."""

    stage: str
    index: int
    entered: int
    completed: int
    r_k: float
    reach_rate: float
    log_leverage: float
    failure_code_hist: dict[str, int]
    mean_steps_used: float
    mean_budget_left: float
    retry_episodes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "index": self.index,
            "entered": self.entered,
            "completed": self.completed,
            "r_k": round(self.r_k, 6),
            "reach_rate": round(self.reach_rate, 6),
            "log_leverage": round(self.log_leverage, 6) if math.isfinite(self.log_leverage) else None,
            "failure_code_hist": dict(self.failure_code_hist),
            "mean_steps_used": round(self.mean_steps_used, 3),
            "mean_budget_left": round(self.mean_budget_left, 3),
            "retry_episodes": self.retry_episodes,
        }


@dataclass(frozen=True)
class FunnelReport:
    """Complete factorized stage-funnel report over a cohort of episodes."""

    total_episodes: int
    accepted_episodes: int
    overall_sr: float
    lscr: float
    product_r_k: float
    tail_conditional_s: float
    stages: tuple[StageFunnelRow, ...]
    first_missed_counts: dict[str, int]
    bottleneck_stage: str | None
    ranked_bottlenecks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_episodes": self.total_episodes,
            "accepted_episodes": self.accepted_episodes,
            "overall_sr": round(self.overall_sr, 6),
            "lscr": round(self.lscr, 6),
            "product_r_k": round(self.product_r_k, 6),
            "tail_conditional_s": round(self.tail_conditional_s, 6),
            "stages": [row.to_dict() for row in self.stages],
            "first_missed_counts": dict(self.first_missed_counts),
            "bottleneck_stage": self.bottleneck_stage,
            "ranked_bottlenecks": list(self.ranked_bottlenecks),
        }

    def to_markdown(self) -> str:
        lines = [
            "# Dexterous Stage-Funnel Attribution Report",
            "",
            f"- Episodes: {self.accepted_episodes}/{self.total_episodes} accepted "
            f"(SR = {self.overall_sr:.3%}, LSCR = {self.lscr:.3%})",
            f"- Factorization: prod(r_k) = {self.product_r_k:.4f}, s(pi) = {self.tail_conditional_s:.4f}",
            f"- Bottleneck stage: `{self.bottleneck_stage or 'none'}`",
            "",
            "| # | Stage | Entered | Completed | r_k | Leverage (1/r_k) | Mean Steps | Mean Budget Left | Failures |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in self.stages:
            lev = f"{row.log_leverage:.2f}" if math.isfinite(row.log_leverage) else "inf"
            fails = ", ".join(f"{k}:{v}" for k, v in sorted(row.failure_code_hist.items())) or "-"
            lines.append(
                f"| {row.index} | `{row.stage}` | {row.entered} | {row.completed} | "
                f"{row.r_k:.3f} | {lev} | {row.mean_steps_used:.1f} | {row.mean_budget_left:.1f} | {fails} |"
            )
        return "\n".join(lines) + "\n"


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _safe_finite_int(val: Any, default: int = 0) -> int:
    return int(_safe_finite_float(val, float(default)))


def _fold_outcomes(raw_outcomes: Any) -> tuple[dict[str, dict[str, Any]], tuple[str, ...]]:
    if isinstance(raw_outcomes, Mapping):
        folded: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for k, v in raw_outcomes.items():
            st = str(k)
            item = dict(v) if isinstance(v, Mapping) else {"ok": bool(getattr(v, "ok", False))}
            item.setdefault("stage", st)
            item.setdefault("code", "E_OK" if item.get("ok") else "E_TIMEOUT")
            if "steps_used" in item:
                item["steps_used"] = max(0.0, _safe_finite_float(item["steps_used"], 0.0))
            folded[st] = item
            order.append(st)
        return folded, tuple(order)
    if isinstance(raw_outcomes, Sequence) and not isinstance(raw_outcomes, str | bytes):
        folded = {}
        order = []
        for entry in raw_outcomes:
            item = dict(entry) if isinstance(entry, Mapping) else {"ok": bool(getattr(entry, "ok", False))}
            st = str(item.get("stage", "unknown"))
            item.setdefault("stage", st)
            item.setdefault("code", "E_OK" if item.get("ok") else "E_TIMEOUT")
            if "steps_used" in item:
                item["steps_used"] = max(0.0, _safe_finite_float(item["steps_used"], 0.0))
            if st not in folded:
                order.append(st)
            folded[st] = item
        return folded, tuple(order)
    return {}, ()


def episode_record_from_sidecar(
    path_or_dict: Path | str | Mapping[str, Any],
    *,
    default_id: str | None = None,
) -> EpisodeStageRecord:
    """Parse a ``quality.json`` sidecar, ``StageRunSummary`` dict, or JSON path."""
    ep_id = default_id or "episode"
    if isinstance(path_or_dict, Path | str):
        p = Path(path_or_dict)
        ep_id = p.stem
        data: Mapping[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = path_or_dict

    ep_id = str(data.get("episode_id") or data.get("seed") or ep_id)
    task = str(data.get("task") or data.get("plugin") or "unknown")
    hand_name = str(data.get("hand_name") or data.get("gripper") or data.get("robot") or "unknown")

    # Support StageRunSummary dicts as well as quality.json sidecars
    attr = data.get("stage_attribution") if isinstance(data.get("stage_attribution"), Mapping) else {}
    raw_outcomes = (
        data.get("last_outcomes")
        or data.get("stage_outcomes")
        or data.get("dexhand_stage_outcomes")
        or attr.get("outcomes")
        or data.get("outcomes")
        or {}
    )
    outcomes, inferred_order = _fold_outcomes(raw_outcomes)

    raw_order = data.get("stages_ordered") or attr.get("stages_ordered") or inferred_order
    stages_ordered = tuple(str(s) for s in raw_order)

    if "accepted" in data:
        accepted = bool(data["accepted"])
    else:
        accepted = bool(data.get("ok", False))

    steps_used = max(0, _safe_finite_int(data.get("steps_used", data.get("frames", 0)), 0))
    step_budget = max(
        0,
        _safe_finite_int(data.get("step_budget", data.get("step_lim", max(steps_used, 1))), max(steps_used, 1)),
    )

    if "retries" in data:
        retries = max(0, _safe_finite_int(data["retries"], 0))
    elif "passes_used" in data:
        retries = max(0, _safe_finite_int(data["passes_used"], 1) - 1)
    else:
        # Count repeated stage executions in history if present
        hist = data.get("history") or attr.get("outcomes")
        if isinstance(hist, Sequence) and not isinstance(hist, str | bytes):
            counts: dict[str, int] = {}
            for h in hist:
                if isinstance(h, Mapping):
                    st = str(h.get("stage", ""))
                    counts[st] = counts.get(st, 0) + 1
            retries = sum(max(0, c - 1) for c in counts.values())
        else:
            retries = 0

    aborted = data.get("aborted")
    abort_reason: str | None = None
    if isinstance(aborted, Mapping):
        abort_reason = aborted.get("reason")
    elif data.get("abort_reason"):
        abort_reason = str(data["abort_reason"])
    elif attr.get("abort_stage") and attr.get("abort_code"):
        abort_reason = f"{attr['abort_stage']}:{attr['abort_code']}"

    return EpisodeStageRecord(
        episode_id=ep_id,
        task=task,
        hand_name=hand_name,
        accepted=accepted,
        stages_ordered=stages_ordered,
        outcomes=outcomes,
        steps_used=steps_used,
        step_budget=step_budget,
        retries=retries,
        abort_reason=abort_reason,
    )


def load_stage_records(paths_or_globs: Sequence[str | Path]) -> list[EpisodeStageRecord]:
    """Load ``EpisodeStageRecord`` entries from ``.json`` sidecars or ``.jsonl`` logs."""
    resolved: list[Path] = []
    for item in paths_or_globs:
        s = str(item)
        matches = sorted(glob.glob(s))
        if matches:
            resolved.extend(Path(m) for m in matches)
        else:
            p = Path(s)
            if p.is_file():
                resolved.append(p)

    records: list[EpisodeStageRecord] = []
    seen: set[Path] = set()
    for path in resolved:
        rp = path.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if path.suffix == ".jsonl":
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                records.append(episode_record_from_sidecar(payload, default_id=f"{path.stem}_{idx}"))
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for idx, entry in enumerate(payload):
                    records.append(episode_record_from_sidecar(entry, default_id=f"{path.stem}_{idx}"))
            else:
                records.append(episode_record_from_sidecar(payload, default_id=path.stem))
    return records


def analyze_stage_funnel(
    records: Sequence[EpisodeStageRecord],
    stage_order: Sequence[str] | None = None,
) -> FunnelReport:
    """Compute factorized conditional stage rates ``r_k``, ``s(pi)``, and bottlenecks."""
    if stage_order is not None:
        ordered = tuple(str(s) for s in stage_order)
    else:
        seen: list[str] = []
        for rec in records:
            for st in rec.stages_ordered:
                if st not in seen:
                    seen.append(st)
            for st in rec.outcomes:
                if st not in seen:
                    seen.append(st)
        ordered = tuple(seen)

    total = len(records)
    accepted_count = sum(1 for r in records if r.accepted)
    overall_sr = (accepted_count / total) if total > 0 else 0.0

    # Prefix survival rho_k(xi) in {0, 1}: stages 0..k all completed with ok=True
    n_stages = len(ordered)
    rho = [[True] * (n_stages + 1) for _ in range(total)]  # rho[ep][0] == True (rho_0 = 1)
    first_missed_counts: dict[str, int] = {st: 0 for st in ordered}
    ep_completed_counts: list[int] = []

    for ep_i, rec in enumerate(records):
        ep_ok_count = 0
        first_miss_found = False
        for k, st in enumerate(ordered, start=1):
            out = rec.outcomes.get(st)
            stage_ok = bool(out and out.get("ok", False))
            if stage_ok:
                ep_ok_count += 1
            prev_alive = rho[ep_i][k - 1]
            alive = prev_alive and stage_ok
            rho[ep_i][k] = alive
            if prev_alive and not stage_ok and not first_miss_found:
                first_missed_counts[st] += 1
                first_miss_found = True
        ep_completed_counts.append(ep_ok_count)

    lscr = (sum(c / n_stages for c in ep_completed_counts) / total) if (total > 0 and n_stages > 0) else 0.0

    rows: list[StageFunnelRow] = []
    prod_r_k = 1.0
    for k, st in enumerate(ordered, start=1):
        entered_eps = [ep_i for ep_i in range(total) if rho[ep_i][k - 1]]
        completed_eps = [ep_i for ep_i in entered_eps if rho[ep_i][k]]
        entered = len(entered_eps)
        completed = len(completed_eps)
        r_k = (completed / entered) if entered > 0 else 0.0
        reach_rate = (completed / total) if total > 0 else 0.0
        log_leverage = (1.0 / r_k) if r_k > 0.0 else float("inf")
        prod_r_k *= r_k

        fail_hist: dict[str, int] = {}
        steps_list: list[float] = []
        budget_left_on_fail: list[float] = []
        retry_eps = 0

        for ep_i in entered_eps:
            rec = records[ep_i]
            out = rec.outcomes.get(st) or {}
            st_steps = _safe_finite_float(out.get("steps_used", 0), float("nan"))
            if math.isfinite(st_steps):
                steps_list.append(st_steps)
            if rec.retries > 0:
                retry_eps += 1
            if not rho[ep_i][k]:
                code = str(out.get("code") or "E_MISSING")
                if code == "E_OK":
                    code = "E_UNKNOWN_FAIL"
                fail_hist[code] = fail_hist.get(code, 0) + 1
                sb = _safe_finite_float(rec.step_budget, 0.0)
                su = _safe_finite_float(rec.steps_used, 0.0)
                budget_left_on_fail.append(max(0.0, sb - su))

        mean_steps = (sum(steps_list) / len(steps_list)) if steps_list else 0.0
        mean_budget_left = (sum(budget_left_on_fail) / len(budget_left_on_fail)) if budget_left_on_fail else 0.0

        rows.append(
            StageFunnelRow(
                stage=st,
                index=k,
                entered=entered,
                completed=completed,
                r_k=r_k,
                reach_rate=reach_rate,
                log_leverage=log_leverage,
                failure_code_hist=fail_hist,
                mean_steps_used=mean_steps,
                mean_budget_left=mean_budget_left,
                retry_episodes=retry_eps,
            )
        )

    if total == 0 or n_stages == 0:
        prod_r_k = 0.0

    # Tail conditional s(pi) = Pr[sigma = 1 | rho_K = 1]
    all_stages_ok_eps = [ep_i for ep_i in range(total) if rho[ep_i][n_stages]]
    if all_stages_ok_eps:
        tail_s = sum(1 for ep_i in all_stages_ok_eps if records[ep_i].accepted) / len(all_stages_ok_eps)
    else:
        tail_s = 0.0

    # Rank bottleneck stages among entered stages with r_k < 1.0 (lowest r_k first, earliest index tie-break)
    failing_rows = [row for row in rows if row.entered > 0 and row.r_k < 1.0]
    failing_rows.sort(key=lambda r: (r.r_k, r.index))
    ranked_bottlenecks = tuple(r.stage for r in failing_rows)
    bottleneck = ranked_bottlenecks[0] if ranked_bottlenecks else None

    return FunnelReport(
        total_episodes=total,
        accepted_episodes=accepted_count,
        overall_sr=overall_sr,
        lscr=lscr,
        product_r_k=prod_r_k,
        tail_conditional_s=tail_s,
        stages=tuple(rows),
        first_missed_counts=first_missed_counts,
        bottleneck_stage=bottleneck,
        ranked_bottlenecks=ranked_bottlenecks,
    )


def compare_funnel_ab(baseline: FunnelReport, candidate: FunnelReport) -> dict[str, Any]:
    """Compare candidate vs baseline funnels under PyRUA-Dex validation selection gate."""
    base_map = {r.stage: r.r_k for r in baseline.stages}
    cand_map = {r.stage: r.r_k for r in candidate.stages}
    all_stages = list(dict.fromkeys([*base_map.keys(), *cand_map.keys()]))
    per_stage_delta = {st: round(cand_map.get(st, 0.0) - base_map.get(st, 0.0), 6) for st in all_stages}

    delta_sr = candidate.overall_sr - baseline.overall_sr
    delta_lscr = candidate.lscr - baseline.lscr
    if candidate.overall_sr > baseline.overall_sr + 1e-12:
        promote = True
    elif abs(delta_sr) <= 1e-12:
        promote = candidate.lscr >= baseline.lscr - 1e-12
    else:
        promote = False

    return {
        "promote": promote,
        "delta_sr": round(delta_sr, 6),
        "delta_lscr": round(delta_lscr, 6),
        "per_stage_delta_r_k": per_stage_delta,
        "baseline_bottleneck": baseline.bottleneck_stage,
        "candidate_bottleneck": candidate.bottleneck_stage,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="globs/paths of episode sidecars or .jsonl logs")
    parser.add_argument("--stage-order", nargs="*", default=None, help="explicit ordered stage names")
    parser.add_argument("--out", type=Path, default=None, help="output JSON report path")
    parser.add_argument("--md", type=Path, default=None, help="output Markdown report path")
    parser.add_argument("--compare-baseline", nargs="+", default=None, help="baseline globs/paths for A/B gate")
    args = parser.parse_args(argv)

    records = load_stage_records(args.inputs)
    report = analyze_stage_funnel(records, stage_order=args.stage_order)
    payload: dict[str, Any] = report.to_dict()

    if args.compare_baseline:
        base_records = load_stage_records(args.compare_baseline)
        order = args.stage_order or [r.stage for r in report.stages]
        base_report = analyze_stage_funnel(base_records, stage_order=order)
        payload["ab_comparison"] = compare_funnel_ab(base_report, report)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(report.to_markdown(), encoding="utf-8")
    if args.out is None and args.md is None:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
