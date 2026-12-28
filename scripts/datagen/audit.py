"""Independent audit of an exported dataset against its raw episodes; the last step before release.

Run with h5py, numpy and scipy (the Isaac env interpreter works, nothing is launched):
    python scripts/datagen/audit.py --dataset output/datagen/office-beans-v3/lerobot/g1d_office_beans_v3
Re-reads every episode's HDF5 (frame counts across state, action and cameras, finite values), recomputes the task's
acceptance from the recorded privileged data (the plugin's audit()) and the motion metrics (motion.py), checks that the
layouts are distinct and reports their coverage. Writes validation_raw.json, layouts.csv and coverage.png (with
matplotlib), then final_validation.json and sha256.json over the whole dataset folder; upload.py refuses a dataset
without them. Episodes whose commands exceed the real arm's limits are listed; --strict-motion fails on any.
"""

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.datagen import _common, depth_video, imaging_quality  # noqa: E402
from scripts.datagen.export import layout_key  # noqa: E402

BINS = 20


def check_episode(path, quality, plugin, *, check_imaging=False, imaging_opts=None):
    """(the plugin's audit metrics with the worst motion metrics, the motion violations) of one raw episode."""
    import h5py

    from scripts.datagen import motion  # needs scipy; rsi_release.py imports this module in the lerobot env

    n = quality["frames"]
    s_keys = list(quality["state_keys"])
    a_keys = list(quality.get("action_keys") or s_keys)
    data = {"state": {}, "action": {}}
    with h5py.File(path, "r") as f:
        for key in s_keys:
            rows = data["state"][key] = f[f"state/{key}s"][()]
            assert rows.shape[0] == n and np.isfinite(rows).all(), (path, "state", key)
        for key in a_keys:
            rows = data["action"][key] = f[f"action/{key}s"][()]
            assert rows.shape[0] == n and np.isfinite(rows).all(), (path, "action", key)
        for camera in quality["cameras"]:
            assert f[f"vision/{camera}/colors"].shape == (n,), (path, camera)
        if quality.get("depth"):
            for dcam in quality["depth"].get("cameras") or ():
                dmeta = depth_video.inspect_hdf5_depth_dataset(
                    f[f"vision/{dcam}/depths"], path=path, key=f"vision/{dcam}/depths"
                )
                assert dmeta["frames"] == n, (path, "depth", dcam, dmeta["frames"], n)
        privileged = {k: f[f"privileged/{k}"][()] for k in f["privileged"]}
    moved = motion.summarize(
        data["state"], data["action"], quality["fps"], quality["joint_names"], quality.get("joint_limits"), privileged
    )
    out = plugin.audit(privileged, quality) | motion.worst(moved)
    if check_imaging:
        cams, reasons = imaging_quality.check_hdf5_episode(path, quality, **(imaging_opts or {}))
        valid_cams = [m for m in cams.values() if int(m.get("frames_sampled", 0)) > 0]
        out["imaging_issues"] = len(reasons)
        if reasons:
            out["imaging_reasons"] = reasons
        if valid_cams:
            out["imaging_white_clip_max"] = max(float(m["white_clip_median"]) for m in valid_cams)
            out["imaging_roi_white_clip_max"] = max(
                float(m.get("roi_white_clip_median", m["white_clip_median"])) for m in valid_cams
            )
            out["imaging_ceil_clip_6_max"] = max(float(m.get("ceil_clip_6_median", 0.0)) for m in valid_cams)
            out["imaging_sobel_mean_min"] = min(float(m.get("sobel_mean_median", 0.0)) for m in valid_cams)
            out["imaging_black_clip_max"] = max(float(m["black_clip_median"]) for m in valid_cams)
            out["imaging_luma_mean_min"] = min(float(m["luma_mean_median"]) for m in valid_cams)
            out["imaging_luma_mean_max"] = max(float(m["luma_mean_median"]) for m in valid_cams)
            out["imaging_dynamic_range_min"] = min(float(m["dynamic_range_median"]) for m in valid_cams)
            out["imaging_sharpness_min"] = min(float(m["sharpness_median"]) for m in valid_cams)
    return out, moved["violations"]


def coverage(qualities):
    """Per labelled object: planned x, y (m) and yaw (deg) ranges and how many of BINS equal bins they fill."""
    rows, report = [], {}
    for q in qualities:
        for label, (pos, wxyz) in sorted(q["planned_poses"].items()):
            yaw = np.degrees(2 * np.arctan2(wxyz[3], wxyz[0]))
            rows.append([q["layout_seed"], q["layout_id"], label, pos[0], pos[1], yaw])
    for label in sorted({r[2] for r in rows}):
        values = np.array([r[3:] for r in rows if r[2] == label])
        report[label] = {}
        for axis, column in zip(("x", "y", "yaw"), values.T):
            low, high = float(column.min()), float(column.max())
            bins = np.clip(((column - low) / (high - low or 1) * BINS).astype(int), 0, BINS - 1)
            report[label][axis] = dict(min=low, max=high, bins_filled=len(set(bins)), bins=BINS)
    return rows, report


def plot(rows, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    labels = sorted({r[2] for r in rows})
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4), layout="constrained", squeeze=False)
    for ax, label in zip(axes[0], labels):
        xy = np.array([r[3:5] for r in rows if r[2] == label]) * 100
        ax.scatter(xy[:, 0], xy[:, 1], s=18, alpha=0.8)
        ax.set(title=label, xlabel="x (cm)", ylabel="y (cm)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=160)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--strict-motion", action="store_true", help="fail if any episode exceeds the real limits")
    parser.add_argument("--strict-twitch", action="store_true", help="fail if any episode exhibits arm twitching")
    parser.add_argument(
        "--check-imaging",
        action="store_true",
        help="scan raw episode frames for overexposure, underexposure, low contrast, and severe blur",
    )
    parser.add_argument(
        "--strict-imaging",
        action="store_true",
        help="fail if any episode exhibits severe imaging defects (implies --check-imaging)",
    )
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="skip writing sha256.json (used when a downstream stage such as finalize regenerates it)",
    )
    imaging_quality.add_imaging_args(parser)
    args = parser.parse_args()
    root = args.dataset
    verification = json.loads((root / "export_verification.json").read_text())
    if verification["status"] != "verified":
        raise SystemExit("export.py did not verify this dataset")
    qualities = json.loads((root / "collection_quality.json").read_text())
    plugin = importlib.import_module(qualities[0]["plugin"])
    do_imaging = bool(args.check_imaging or args.strict_imaging)
    imaging_opts = imaging_quality.imaging_kwargs_from_args(args) if do_imaging else None
    metrics, over, twitched, imaging_bad = [], {}, {}, {}
    for i, q in enumerate(qualities):
        episode_metrics, violations = check_episode(
            Path(q["raw"]),
            q,
            plugin,
            check_imaging=do_imaging,
            imaging_opts=imaging_opts,
        )
        metrics.append(episode_metrics)
        if violations:
            over[Path(q["raw"]).name] = violations
        if episode_metrics.get("motion_twitch", 0) > 0:
            raw_path = Path(q["raw"])
            ep_key = f"{i}:{raw_path.parent.name}/{raw_path.name}" if raw_path.parent.name else f"{i}:{raw_path.name}"
            twitched[ep_key] = {
                k: episode_metrics[k]
                for k in (
                    "motion_rev_burst_max",
                    "motion_speed_max",
                    "motion_track_err_max",
                    "motion_osc_wiggle_max",
                )
                if k in episode_metrics
            }
        if do_imaging and episode_metrics.get("imaging_issues", 0) > 0:
            raw_path = Path(q["raw"])
            ep_key = f"{i}:{raw_path.parent.name}/{raw_path.name}" if raw_path.parent.name else f"{i}:{raw_path.name}"
            imaging_bad[ep_key] = {
                "reasons": episode_metrics.get("imaging_reasons", []),
                **{
                    k: episode_metrics[k]
                    for k in (
                        "imaging_white_clip_max",
                        "imaging_roi_white_clip_max",
                        "imaging_ceil_clip_6_max",
                        "imaging_sobel_mean_min",
                        "imaging_black_clip_max",
                        "imaging_luma_mean_min",
                        "imaging_luma_mean_max",
                        "imaging_dynamic_range_min",
                        "imaging_sharpness_min",
                    )
                    if k in episode_metrics
                },
            }
        if (i + 1) % 10 == 0:
            print(f"audit {i + 1}/{len(qualities)}: pass", flush=True)
    if len({layout_key(q) for q in qualities}) != len(qualities):
        raise SystemExit("Duplicate layouts in the dataset")
    if args.strict_motion and over:
        raise SystemExit(f"{len(over)} episodes exceed the real arm's limits: {json.dumps(over)}")
    if args.strict_twitch and twitched:
        raise SystemExit(f"{len(twitched)} episodes exhibit arm twitching: {json.dumps(twitched)}")
    if args.strict_imaging and imaging_bad:
        raise SystemExit(f"{len(imaging_bad)} episodes fail imaging quality checks: {json.dumps(imaging_bad)}")
    rows, report = coverage(qualities)
    numeric = {k for m in metrics for k, v in m.items() if isinstance(v, int | float)}
    summary = {
        k: dict(min=min(m[k] for m in metrics if k in m), max=max(m[k] for m in metrics if k in m))
        for k in sorted(numeric)
    }
    validation = dict(
        episodes=len(qualities),
        frames=sum(q["frames"] for q in qualities),
        metrics=summary,
        coverage=report,
        motion_over_real_limits=over,
        motion_twitch=twitched,
    )
    if do_imaging:
        validation["imaging_issues"] = imaging_bad
    (root / "validation_raw.json").write_text(json.dumps(validation, indent=2) + "\n")
    header = "layout_seed,layout_id,label,x,y,yaw_deg\n"
    (root / "layouts.csv").write_text(header + "".join(",".join(map(str, r)) + "\n" for r in rows))
    plotted = plot(rows, root / "coverage.png")
    audit_summary = dict(
        episodes=len(qualities),
        recomputed_acceptance=True,
        distinct_layouts=True,
        coverage_plot=plotted,
        motion_over_real_limits=len(over),
        motion_twitch=len(twitched),
    )
    if do_imaging:
        audit_summary["imaging_issues"] = len(imaging_bad)
    final = dict(
        status="validated",
        acceptance_version=qualities[0]["acceptance_version"],
        export=verification,
        audit=audit_summary,
    )
    (root / "final_validation.json").write_text(json.dumps(final, indent=2) + "\n")
    if not args.skip_checksums:
        write_checksums(root)
    print(json.dumps(dict(final, metrics=summary)), flush=True)


def sha256(path):
    return _common.sha256_file(path)


def write_checksums(root):
    """sha256.json over every file of the dataset folder; upload.py verifies the remote copy against it."""
    root = Path(root)
    sums = _common.sha256_tree(root, exclude_names=("sha256.json",))
    _common.atomic_write_json(root / "sha256.json", sums, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
