"""Dual-Loop RSI Scoring, Counterfactual Attribution, and Iso-Budget Allocation (stdlib + numpy only).

Addresses the three core failure modes of naive RSI on embodied benchmarks:
1. Zero-SR Gradient Blindness: blends strict acceptance `SR` with continuous milestone `progress in [0, 1]`
   (`S_strict` + `S_prog`) so hard G2/G3 tasks with 0% binary success still provide diagnostic priority.
2. Unstable Interaction Metrics: computes zero-safe combinatorial interaction gap `delta_int(k) in [-1, 1]`
   using Laplace-smoothed multiplicative expectations (never divides by zero or explodes at G0 == 0).
3. Data Volume vs Mixture Confounding: supports BOTH controlled protocols:
   - `iso_budget`: fixed total episodes (e.g. N = 10,000) reallocated across tasks x strata with an
     anti-forgetting anchor floor (`anchor_floor >= 0.25`) so G0 never regresses.
   - `staged_expansion`: staged growth (e.g. 6k -> 8k -> 10k) with paired uniform-random control baselines
     at exact iso-budget checkpoints.
   Plus L3->L2 boundary proxy routing (`frontier` stratum inside outer 25% of L2, zero L3 leakage) and
   outer-loop shadow overfitting / saturation governance (`evaluate_outer_loop`).
"""

from __future__ import annotations

import math

DIMS = ("spatial", "visual", "object", "camera", "language")
DIAG_AXES = ("spatial", "visual", "object", "camera", "language_lex", "language_ref")
TIER_WEIGHTS = {"G0": 0.15, "G1": 0.25, "G2": 0.35, "G3": 0.25}


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / total))
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_mcnemar(prev_ok: list[bool], curr_ok: list[bool]) -> dict:
    """Paired McNemar test on matched benchmark episodes (prev round vs current round)."""
    if len(prev_ok) != len(curr_ok):
        raise ValueError("prev_ok and curr_ok must have identical length")
    b = sum(1 for p, c in zip(prev_ok, curr_ok) if p and not c)  # regressions
    c = sum(1 for p, c in zip(prev_ok, curr_ok) if not p and c)  # improvements
    n = b + c
    if n == 0:
        return {"b_regressed": 0, "c_improved": 0, "chi2": 0.0, "p_value": 1.0, "net_gain": 0}
    chi2 = ((abs(b - c) - 1.0) ** 2) / n if abs(b - c) >= 1 else 0.0
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "b_regressed": b,
        "c_improved": c,
        "chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
        "net_gain": c - b,
    }


def interaction_gap(
    g0_sr: float,
    gk_sr: float,
    diag_axis_srs: dict[str, float],
    *,
    eps: float = 1e-3,
) -> dict:
    """Zero-safe combinatorial interaction gap Delta_int(k) in [-1.0, 1.0].

    Computes both:
      - `additive_expected = max(0, G0 - sum_d max(0, G0 - SR_d))`
      - `mult_expected     = G0 * prod_d min(1, (SR_d + eps) / (G0 + eps))`
      - `delta_int         = mult_expected - Gk`  (> 0 => super-additive combinatorial collapse)
    Always finite and bounded even when G0 == 0 or any single-axis SR == 0.
    """
    g0 = max(0.0, min(1.0, float(g0_sr)))
    gk = max(0.0, min(1.0, float(gk_sr)))
    drops = {}
    ratio_prod = 1.0
    for ax, raw_sr in diag_axis_srs.items():
        sr = max(0.0, min(1.0, float(raw_sr)))
        drops[ax] = round(max(0.0, g0 - sr), 4)
        ratio = min(1.0, (sr + eps) / (g0 + eps))
        ratio_prod *= ratio
    add_exp = max(0.0, g0 - sum(drops.values()))
    mult_exp = g0 * ratio_prod
    delta_int = max(-1.0, min(1.0, mult_exp - gk))
    return {
        "g0_sr": round(g0, 4),
        "gk_sr": round(gk, 4),
        "per_axis_drop": drops,
        "additive_expected": round(add_exp, 4),
        "mult_expected": round(mult_exp, 4),
        "delta_int": round(delta_int, 4),
    }


def _agg_episodes(rows: list[dict]) -> dict:
    n = len(rows)
    acc = sum(1 for r in rows if r.get("accepted"))
    prog = sum(float(r.get("progress", 1.0 if r.get("accepted") else 0.0)) for r in rows)
    sr = acc / n if n else 0.0
    mp = prog / n if n else 0.0
    lo, hi = wilson_ci(acc, n)
    return {
        "episodes": n,
        "accepted": acc,
        "success_rate": round(sr, 4),
        "ci95": [lo, hi],
        "mean_progress": round(mp, 4),
    }


def score_benchmark(episodes: list[dict], *, weights: dict[str, float] | None = None) -> dict:
    """Compute hierarchical dual-score evaluation report from per-episode results.

    Each episode dict expects:
      - `task`: task name
      - `set`: e.g. `"G0"`, `"G1"`, `"G2"`, `"G3"`, `"diag_spatial_L2"`, `"diag_language_lex_L3"`, ...
      - `accepted`: bool (strict plugin acceptance)
      - `progress`: optional float in [0, 1] (continuous milestone progress; defaults to float(accepted))
    """
    w = dict(TIER_WEIGHTS if weights is None else weights)
    by_set: dict[str, list[dict]] = {}
    by_task: dict[str, list[dict]] = {}
    for ep in episodes:
        raw_s = str(ep.get("set") or "")
        s = raw_s.removeprefix("shadow_") if raw_s.startswith("shadow_G") else raw_s
        by_set.setdefault(s, []).append(ep)
        if ep.get("task"):
            by_task.setdefault(str(ep["task"]), []).append(ep)

    tiers = {g: _agg_episodes(by_set.get(g, [])) for g in ("G0", "G1", "G2", "G3")}
    present_w = {g: w[g] for g in ("G0", "G1", "G2", "G3") if tiers[g]["episodes"] > 0}
    w_sum = sum(present_w.values()) or 1.0
    s_strict = sum((present_w[g] / w_sum) * tiers[g]["success_rate"] for g in present_w)
    s_prog = sum((present_w[g] / w_sum) * tiers[g]["mean_progress"] for g in present_w)

    g0_sr = tiers["G0"]["success_rate"]
    r_gen = (
        0.0
        if g0_sr < 1e-6
        else min(1.0, (0.5 * tiers["G2"]["success_rate"] + 0.5 * tiers["G3"]["success_rate"]) / g0_sr)
    )

    # Single-axis matched counterfactual diagnostics (separating language_lex vs language_ref)
    diagnostics: dict[str, dict] = {}
    for ax in DIAG_AXES:
        per_lv = {}
        for lv in (1, 2, 3):
            key = f"diag_{ax}_L{lv}"
            agg = _agg_episodes(by_set.get(key, []))
            agg["drop_from_g0"] = round(max(0.0, g0_sr - agg["success_rate"]), 4) if agg["episodes"] else 0.0
            per_lv[f"L{lv}"] = agg
        diagnostics[ax] = per_lv

    # Zero-safe combinatorial interaction gap per level k in {1, 2, 3}
    interactions = {}
    for k in (1, 2, 3):
        axis_srs = {}
        for ax in ("spatial", "visual", "object", "camera"):
            if diagnostics[ax][f"L{k}"]["episodes"] > 0:
                axis_srs[ax] = diagnostics[ax][f"L{k}"]["success_rate"]
        # Fold language_lex and language_ref using the worse (bottleneck) language SR
        lang_cands = [
            diagnostics[lax][f"L{k}"]["success_rate"]
            for lax in ("language_lex", "language_ref")
            if diagnostics[lax][f"L{k}"]["episodes"] > 0
        ]
        if lang_cands:
            axis_srs["language"] = min(lang_cands)
        interactions[f"G{k}"] = interaction_gap(g0_sr, tiers[f"G{k}"]["success_rate"], axis_srs)

    # Per-task hierarchical breakdown
    task_scores = {}
    for tname, trows in sorted(by_task.items()):
        t_tiers = {
            g: _agg_episodes([r for r in trows if str(r.get("set") or "").removeprefix("shadow_") == g])
            for g in ("G0", "G1", "G2", "G3")
        }
        tw = {g: w[g] for g in ("G0", "G1", "G2", "G3") if t_tiers[g]["episodes"] > 0}
        tw_sum = sum(tw.values()) or 1.0
        ts = sum((tw[g] / tw_sum) * t_tiers[g]["success_rate"] for g in tw)
        tp = sum((tw[g] / tw_sum) * t_tiers[g]["mean_progress"] for g in tw)
        task_scores[tname] = {
            "S_strict": round(ts, 4),
            "S_prog": round(tp, 4),
            "tiers": t_tiers,
        }

    return {
        "S_strict": round(s_strict, 4),
        "S_prog": round(s_prog, 4),
        "R_gen": round(r_gen, 4),
        "tiers": tiers,
        "diagnostics": diagnostics,
        "interactions": interactions,
        "tasks": task_scores,
    }


def _largest_remainder(weights: dict[str, float], total: int, *, min_each: int = 0) -> dict[str, int]:
    """Deterministic integer budget allocation summing strictly to `total`."""
    keys = sorted(weights)
    if not keys or total <= 0:
        return {k: 0 for k in keys}
    if min_each * len(keys) > total:
        raise ValueError(f"min_each={min_each} * {len(keys)} exceeds total={total}")
    rem_total = total - min_each * len(keys)
    w_sum = sum(max(0.0, weights[k]) for k in keys)
    if w_sum <= 0:
        raw = {k: rem_total / len(keys) for k in keys}
    else:
        raw = {k: rem_total * max(0.0, weights[k]) / w_sum for k in keys}
    floors = {k: min_each + int(math.floor(raw[k])) for k in keys}
    leftover = total - sum(floors.values())
    order = sorted(keys, key=lambda k: (-(raw[k] - math.floor(raw[k])), k))
    for k in order[:leftover]:
        floors[k] += 1
    return floors


def allocate_rsi_budget(
    report: dict,
    *,
    total_budget: int = 10000,
    mode: str = "iso_budget",
    prev_budget: int = 6000,
    anchor_floor: float = 0.25,
    temperature: float = 1.0,
) -> dict:
    """Compute next-round RSI data budget allocation across tasks and strata.

    Modes:
      - `iso_budget`: Reallocates fixed `total_budget` (e.g. 10,000) across anchor + targeted strata.
      - `staged_expansion`: Allocates the incremental delta `total_budget - prev_budget` (e.g. 6k -> 8k -> 10k).
    """
    if mode not in ("iso_budget", "staged_expansion"):
        raise ValueError(f"mode must be 'iso_budget' or 'staged_expansion', got {mode!r}")
    tasks = report.get("tasks") or {}
    if not tasks:
        raise ValueError("report['tasks'] is empty")

    budget = total_budget if mode == "iso_budget" else max(0, total_budget - prev_budget)
    if budget <= 0:
        raise ValueError(f"Effective allocation budget must be positive, got {budget}")

    # 1. Task deficit combines binary failure (0.7) + milestone progress deficit (0.3) so 0%-SR tasks still rank cleanly
    task_deficits = {}
    for tname, tinfo in tasks.items():
        d_strict = max(0.0, 1.0 - float(tinfo["S_strict"]))
        d_prog = max(0.0, 1.0 - float(tinfo["S_prog"]))
        deficit = 0.7 * d_strict + 0.3 * d_prog
        task_deficits[tname] = max(0.05, deficit) ** (1.0 / max(0.1, temperature))

    # Split budget into anti-forgetting anchor pool + diagnostic targeted pool
    anchor_total = int(round(budget * max(0.0, min(0.6, anchor_floor))))
    targeted_total = budget - anchor_total

    anchor_by_task = _largest_remainder({t: 1.0 for t in tasks}, anchor_total)
    targeted_by_task = _largest_remainder(task_deficits, targeted_total)

    # 2. Axis diagnostics + L3->L2 boundary proxy + combinatorial interaction trigger
    diags = report.get("diagnostics") or {}
    axis_priority: dict[str, float] = {}
    boundary_proxy_axes: list[str] = []

    def _diag_sr(bucket: dict) -> float | None:
        return float(bucket["success_rate"]) if bucket and int(bucket.get("episodes", 0)) > 0 else None

    for ax in DIMS:
        if ax == "language":
            l2_cands = [
                v
                for v in (
                    _diag_sr(diags.get("language_lex", {}).get("L2")),
                    _diag_sr(diags.get("language_ref", {}).get("L2")),
                )
                if v is not None
            ]
            l2_sr = min(l2_cands) if l2_cands else 1.0
            l3_drop = max(
                diags.get("language_lex", {}).get("L3", {}).get("drop_from_g0", 0.0),
                diags.get("language_ref", {}).get("L3", {}).get("drop_from_g0", 0.0),
            )
            l2_drop = max(
                diags.get("language_lex", {}).get("L2", {}).get("drop_from_g0", 0.0),
                diags.get("language_ref", {}).get("L2", {}).get("drop_from_g0", 0.0),
            )
        else:
            cand = _diag_sr(diags.get(ax, {}).get("L2"))
            l2_sr = cand if cand is not None else 1.0
            l2_drop = diags.get(ax, {}).get("L2", {}).get("drop_from_g0", 0.0)
            l3_drop = diags.get(ax, {}).get("L3", {}).get("drop_from_g0", 0.0)
        # L3->L2 boundary proxy: L3 fails severely while L2 is already moderate/strong -> boost L2 outer frontier
        if l3_drop >= 0.20 and l2_sr >= 0.65:
            boundary_proxy_axes.append(ax)
        axis_priority[ax] = round(max(0.05, 0.65 * l2_drop + 0.35 * l3_drop), 4)

    inter = report.get("interactions") or {}
    combo_trigger = (
        float(inter.get("G2", {}).get("delta_int", 0.0)) >= 0.10
        or float(inter.get("G3", {}).get("delta_int", 0.0)) >= 0.12
    )
    top_weak_axes = sorted(DIMS, key=lambda d: (-axis_priority[d], d))[:2]

    # Build normalized L0-L2 level_weights per axis (strictly capped at L2!)
    targeted_level_weights = {}
    for ax in DIMS:
        p = axis_priority[ax]
        if p >= 0.25 or ax in boundary_proxy_axes:
            targeted_level_weights[ax] = [0.05, 0.20, 0.75]
        elif p >= 0.12:
            targeted_level_weights[ax] = [0.10, 0.30, 0.60]
        else:
            targeted_level_weights[ax] = [0.20, 0.40, 0.40]

    # Partition each task's targeted budget across: standard_targeted, frontier_proxy, combo_L2
    strata = []
    for tname in sorted(tasks):
        if anchor_by_task[tname] > 0:
            strata.append(
                {
                    "name": f"{tname}_anchor",
                    "why": "Anti-forgetting L0/L1 anchor floor preserving G0/G1 performance",
                    "task": tname,
                    "target": anchor_by_task[tname],
                    "level_weights": {d: [0.35, 0.45, 0.20] for d in DIMS},
                    "frontier": False,
                }
            )
        t_bud = targeted_by_task[tname]
        if t_bud <= 0:
            continue
        sub_w = {"targeted": 0.50}
        if boundary_proxy_axes:
            sub_w["frontier"] = 0.25
        if combo_trigger:
            sub_w["combo"] = 0.25
        sub_alloc = _largest_remainder(sub_w, t_bud)

        if sub_alloc.get("targeted", 0) > 0:
            strata.append(
                {
                    "name": f"{tname}_targeted",
                    "why": f"Diagnostic-weighted L0-L2 sampling targeting weak axes {top_weak_axes}",
                    "task": tname,
                    "target": sub_alloc["targeted"],
                    "level_weights": targeted_level_weights,
                    "frontier": False,
                }
            )
        if sub_alloc.get("frontier", 0) > 0:
            strata.append(
                {
                    "name": f"{tname}_frontier_proxy",
                    "why": f"L3->L2 boundary proxy (outer 25% of L2, zero L3 leakage) for {boundary_proxy_axes}",
                    "task": tname,
                    "target": sub_alloc["frontier"],
                    "levels": {d: 2 if d in boundary_proxy_axes else 1 for d in DIMS},
                    "frontier": True,
                    "frontier_axes": list(boundary_proxy_axes),
                }
            )
        if sub_alloc.get("combo", 0) > 0:
            strata.append(
                {
                    "name": f"{tname}_combo_L2",
                    "why": f"Combinatorial interaction trigger (Delta_int >= 0.10) pairing {top_weak_axes} at L2",
                    "task": tname,
                    "target": sub_alloc["combo"],
                    "levels": {d: 2 if d in top_weak_axes else 1 for d in DIMS},
                    "frontier": False,
                }
            )

    return {
        "mode": mode,
        "total_allocated": sum(s["target"] for s in strata),
        "anchor_total": anchor_total,
        "targeted_total": targeted_total,
        "axis_priority": axis_priority,
        "boundary_proxy_axes": boundary_proxy_axes,
        "combo_trigger": combo_trigger,
        "top_weak_axes": top_weak_axes,
        "strata": strata,
    }


def uniform_control_budget(tasks: list[str], total_budget: int) -> dict:
    """Budget-matched uniform control recipe (for scientific iso-data comparison against RSI)."""
    alloc = _largest_remainder({t: 1.0 for t in tasks}, total_budget)
    strata = [
        {
            "name": f"{t}_uniform",
            "why": "Uniform-random iso-budget control baseline (L0:10%, L1:30%, L2:60%)",
            "task": t,
            "target": alloc[t],
            "level_weights": {d: [0.10, 0.30, 0.60] for d in DIMS},
            "frontier": False,
        }
        for t in sorted(tasks)
        if alloc[t] > 0
    ]
    return {"mode": "uniform_control", "total_allocated": sum(s["target"] for s in strata), "strata": strata}


def evaluate_outer_loop(
    bench_report: dict,
    shadow_report: dict | None = None,
    *,
    overfit_threshold: float = 0.08,
    g0_sat: float = 0.95,
    g1_sat: float = 0.90,
) -> dict:
    """Outer-loop benchmark governance: detects shadow overfitting and task/tier saturation.

    Never mutates a frozen `@v1` benchmark in place; instead produces an auditable recommendation
    for versioning `@v2` (graduating saturated tasks to regression-only weight and shifting weight
    toward Tier-3/Tier-4 and G2/G3).
    """
    alerts = []
    recommendations = []

    shadow_gap = None
    overfit_alert = False
    if shadow_report is not None:
        shadow_gap = round(float(bench_report["S_strict"]) - float(shadow_report["S_strict"]), 4)
        if shadow_gap > overfit_threshold:
            overfit_alert = True
            alerts.append(f"benchmark_overfitting: bench-shadow gap {shadow_gap:+.1%} > {overfit_threshold:.0%}")
            recommendations.append("Rotate shadow seed into next benchmark version and raise anchor_floor >= 0.35.")

    saturated_tasks = []
    for tname, tinfo in (bench_report.get("tasks") or {}).items():
        g0 = tinfo["tiers"]["G0"]["success_rate"]
        g1 = tinfo["tiers"]["G1"]["success_rate"]
        if tinfo["tiers"]["G0"]["episodes"] > 0 and tinfo["tiers"]["G1"]["episodes"] > 0:
            if g0 >= g0_sat and g1 >= g1_sat:
                saturated_tasks.append(tname)

    if saturated_tasks:
        alerts.append(f"saturated_tasks: {saturated_tasks}")
        recommendations.append(
            f"Keep @v1 frozen; in @v2 reweight saturated tasks {saturated_tasks} to regression-only (0.05) "
            "and shift benchmark share to Tier-3/Tier-4 and G2/G3."
        )

    overall_g0 = bench_report["tiers"]["G0"]["success_rate"]
    overall_g1 = bench_report["tiers"]["G1"]["success_rate"]
    tier_saturated = overall_g0 >= g0_sat and overall_g1 >= g1_sat
    if tier_saturated:
        alerts.append("tier_g0_g1_saturated")
        recommendations.append("In @v2 shift tier weights from (0.15,0.25,0.35,0.25) to (0.05,0.15,0.40,0.40).")

    return {
        "shadow_gap": shadow_gap,
        "overfit_alert": overfit_alert,
        "saturated_tasks": saturated_tasks,
        "tier_saturated": tier_saturated,
        "alerts": alerts,
        "recommendations": recommendations,
    }
