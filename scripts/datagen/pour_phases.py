"""Sub-task and per-arm skill labels of g1d_pour_beans_plus episodes, read off what each episode recorded (privileged
cup poses and gripper commands, the commanded arm joints) after collection: no re-run, for any expert of the task's
cup-to-cup script (scripts/g1d/scripted_demo.py cup_to_cup_actions).

Sub-tasks (the whole robot), in order, one per frame:
    reach    both hands go to their cups                     until a gripper is commanded closed
    grasp    the grippers close on the cups                  until a cup stands LIFT_M above where it stood
    lift     both cups up: the source to the pour start, the target up in front of the chest
    pour     the source cup rolls over the target mouth and back upright: the stretch around its largest tilt where
             it leans TILT_DEG past how it hung in the grip (its median tilt over the CARRY_FRAMES after the lift: a
             cup held by a handle or low on a tapered wall hangs 10-15 deg off vertical through the whole carry),
             or until the source cup starts down to the table (DESCENT_M below where it poured) when the pour turned
             it in the grip and it comes back down tilted (it rights itself on the table once let go)
    place    both cups back down to their places            until a gripper is commanded open again
    release  the grippers open                               until both are commanded fully open (OPEN_FULL)
    retreat  the hands back off                              until the commanded arm joints stop moving
    hold     the hands hold still to the end (none when the episode ran to the step limit)
Skills (each arm) take the same boundaries from the arm's own gripper and cup: reach, grasp, lift, pour (the source
hand) or present (the target hand holding its cup under the stream), place, release, retreat, hold. An episode whose
boundaries are not in this order is an error, never a guessed label.

    python scripts/datagen/pour_phases.py report --run <run_batch output> --layouts <Assets/Eval_Layout/RoboDojo>
    python scripts/datagen/pour_phases.py label <LeRobot dataset> --layouts <Assets/Eval_Layout/RoboDojo>
    python scripts/datagen/pour_phases.py agree --run <run_batch output> [--run ...] --layouts <...> [--json <out>]
report segments a run's accepted raw episodes and prints the boundaries; label adds the int64 frame features
subtask_index, skill_index_left and skill_index_right (indices into SUBTASKS / SKILLS) to an export.py dataset's
data/ parquet files, meta/info.json and meta/stats.json, writes meta/subtasks.json (the names, and per episode the
segments with a zh / en instruction for each sub-task) and reloads the dataset to check; run it before audit.py,
which hashes the dataset folder. Episodes are matched to their HDF5 through collection_quality.json.
Expert v7 also records the script's own step per arm and frame (privileged/phase). agree compares the skill labels
with those steps (EXPERT_SKILL: the skill each step is): the share of frames that agree per hand and per skill, and
how many frames each skill's label starts after the expert's; label writes each episode's share to meta/subtasks.json
("expert_agreement"). The labels stay the ones read off the poses: the same rule for every expert.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SUBTASKS = ("reach", "grasp", "lift", "pour", "place", "release", "retreat", "hold")
SKILLS = ("reach", "grasp", "lift", "pour", "present", "place", "release", "retreat", "hold")
FEATURES = ("subtask_index", "skill_index_left", "skill_index_right")
HANDS = ("left", "right")  # privileged/grip_command columns (plugins: sorted gripper keys)
CLOSED, OPEN_FULL = 0.5, 0.95  # gripper command, 0 closed .. 1 open (scripts/datagen/CONTRACT.md)
LIFT_M = 0.01
TILT_DEG = 10.0
DESCENT_M = 0.05
CARRY_FRAMES = 50
STILL_RAD = 1e-4  # per frame, any commanded arm joint
TEXT = {
    "reach": {"zh": "伸手去拿{src}和{tgt}", "en": "Reach for {src} and {tgt}."},
    "grasp": {
        "zh": "{sh}抓住{src}，{th}抓住{tgt}",
        "en": "Grasp {src} with the {sh} hand and {tgt} with the {th} hand.",
    },
    "lift": {"zh": "拿起两个杯子，把{src}举到{tgt}上方", "en": "Lift both cups and bring {src} over {tgt}."},
    "pour": {"zh": "把{beans}从{src}倒进{tgt}", "en": "Pour the {beans} from {src} into {tgt}."},
    "place": {"zh": "把两个杯子放回桌上", "en": "Put both cups back down on the table."},
    "release": {"zh": "松开两个杯子", "en": "Let go of both cups."},
    "retreat": {"zh": "双手从杯子旁移开", "en": "Move both hands away from the cups."},
    "hold": {"zh": "双手保持不动", "en": "Hold both hands still."},
}
SKILL_TEXT = {
    "reach": "move the open hand to its cup",
    "grasp": "close the gripper on the cup",
    "lift": "lift the cup (source: on to the pour start; target: up in front of the chest)",
    "pour": "roll the source cup over the target mouth and back upright",
    "present": "hold the target cup still under the stream",
    "place": "bring the cup back down to where it stood",
    "release": "open the gripper",
    "retreat": "back the open hand off the cup",
    "hold": "hold the hand still",
}
HAND_NAMES = {"left": {"zh": "左手", "en": "left"}, "right": {"zh": "右手", "en": "right"}}
# the skill each step of the expert's script is (scripts/g1d/cup_to_cup_phases.py C2C_PHASES, recorded per arm and
# frame by expert v7 as privileged/phase, its names in the sidecar's "phases"): the source hand's clear (off the
# target's lip) belongs to its pour as in the script, parked (the arm done, the other still placing) holds
EXPERT_SKILL = {
    **dict.fromkeys(("hover", "approach", "slide_in"), "reach"),
    "close": "grasp",
    **dict.fromkeys(("raise", "rise", "carry", "descend", "ready", "settle"), "lift"),
    **dict.fromkeys(("roll", "pour", "shake", "upright", "clear"), "pour"),
    "present": "present",
    **dict.fromkeys(("unwind", "up", "over", "down"), "place"),
    "open": "release",
    **dict.fromkeys(("retreat", "back"), "retreat"),
    **dict.fromkeys(("parked", "hold"), "hold"),
}


def tilt_deg(poses):
    """Degrees between a cup's axis and the vertical per frame, from (n, 7) poses (xyz, quaternion wxyz)."""
    x, y = poses[:, 4], poses[:, 5]
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def first(mask, start, what):
    hits = np.flatnonzero(mask[start:])
    if not len(hits):
        raise ValueError(f"no {what} after frame {start}")
    return start + int(hits[0])


def events(cup_poses, grip, joints, source_hand):
    """Sub-task bounds (frame where each of SUBTASKS starts) and each hand's skill bounds, from (n, 2, 7) cup poses
    (source, target), (n, 2) gripper commands (left, right) and (n, 14) commanded arm joints."""
    n = len(grip)
    tilt = tilt_deg(cup_poses[:, 0])
    top = int(np.argmax(tilt))
    lifted = first(cup_poses[:, 0, 2] - cup_poses[0, 0, 2] > LIFT_M, 0, "source cup lifted")
    if lifted >= top:
        raise ValueError(f"the source cup tilted most (frame {top}) before it was lifted (frame {lifted})")
    hung = float(np.median(tilt[lifted : min(lifted + CARRY_FRAMES, top)]))
    if tilt[top] <= hung + TILT_DEG:
        raise ValueError(f"the source cup never leaned {TILT_DEG} deg past its {hung:.0f} deg in the grip")
    below = tilt < hung + TILT_DEG
    upright = np.flatnonzero(below[:top])
    down = cup_poses[:, 0, 2] < cup_poses[top, 0, 2] - DESCENT_M
    back = first(below | down, top, "source cup back upright or down")
    pour = int(upright[-1]) + 1 if len(upright) else 0, back
    moving = np.flatnonzero(np.abs(np.diff(joints, axis=0)).max(axis=1) > STILL_RAD)
    still = min(int(moving[-1]) + 2, n) if len(moving) else 0
    hands = {}
    for j, hand in enumerate(HANDS):
        cup = 0 if hand == source_hand else 1
        z = cup_poses[:, cup, 2] - cup_poses[0, cup, 2]
        close = first(grip[:, j] < CLOSED, 0, f"{hand} gripper closing")
        reopen = first(grip[:, j] >= CLOSED, close, f"{hand} gripper opening")
        opened = first(grip[:, j] >= OPEN_FULL, reopen, f"{hand} gripper fully open") + 1
        lift = first(z > LIFT_M, close, f"{hand} hand's cup lifted")
        hands[hand] = [0, close, lift, *pour, reopen, opened, max(still, opened)]
    whole = [0, *(min(h[k] for h in hands.values()) for k in (1, 2)), *pour]
    whole += [min(h[5] for h in hands.values()), max(h[6] for h in hands.values())]
    whole.append(max(still, whole[-1]))
    for name, bounds in (("sub-tasks", whole), *hands.items()):
        if not (all(a < b for a, b in zip(bounds[:7], bounds[1:7])) and bounds[6] <= bounds[7] <= n):
            raise ValueError(f"{name} bounds out of order: {dict(zip(SUBTASKS, bounds))} of {n} frames")
    return whole, hands


def segment(cup_poses, grip, joints, source_hand):
    """(subtask_index, skill_index_left, skill_index_right) per frame, and the bounds of events()."""
    whole, hands = events(cup_poses, grip, joints, source_hand)
    frames = np.arange(len(grip))
    subtask = np.searchsorted(whole[1:], frames, side="right")
    skills = []
    for hand in HANDS:
        names = ["present" if s == "pour" and hand != source_hand else s for s in SUBTASKS]
        index = np.array([SKILLS.index(s) for s in names])
        skills.append(index[np.searchsorted(hands[hand][1:], frames, side="right")])
    return subtask, skills[0], skills[1], (whole, hands)


def instructions(generalization):
    """{sub-task: {"zh", "en"}} for a layout's Generalization (cup names, bean kind, source hand)."""
    from scripts.g1d.prepare_pour_half_layouts import BEANS

    names, source = generalization["names"], generalization["hand"]
    target = HANDS[1 - HANDS.index(source)]
    out = {s: {} for s in SUBTASKS}
    for lang in ("zh", "en"):
        fill = dict(
            src=names[lang]["source_cup"],
            tgt=names[lang]["target_cup"],
            beans=BEANS[generalization["beans"]["kind"]]["name"][lang],
            sh=HAND_NAMES[source][lang],
            th=HAND_NAMES[target][lang],
        )
        for s in SUBTASKS:
            out[s][lang] = TEXT[s][lang].format(**fill)
    return out


def spans(bounds, names, n):
    ends = [*bounds[1:], n]
    return [dict(name=s, start=int(a), end=int(b)) for s, a, b in zip(names, bounds, ends) if b > a]


def read_episode(hdf5, layout):
    import h5py

    with h5py.File(hdf5, "r") as f:
        poses, grip = f["privileged/cup_poses"][()], f["privileged/grip_command"][()]
        joints = np.concatenate([f[f"action/{h}_arm_joint_states"][()] for h in HANDS], axis=1)
    generalization = json.loads(Path(layout).read_text(encoding="utf-8"))["Generalization"]
    return poses, grip, joints, generalization


def read_phase(hdf5):
    """The expert's recorded steps (n, 2) of an episode, None before expert v7."""
    import h5py

    with h5py.File(hdf5, "r") as f:
        return f["privileged/phase"][()] if "privileged/phase" in f else None


def expert_skills(phase, names):
    """(n, 2) SKILLS indices (left, right) of the expert's steps: (n, 2) indices into `names` (the sidecar's phases)."""
    unknown = sorted(set(names) - set(EXPERT_SKILL))
    if unknown:
        raise ValueError(f"expert steps without a skill: {unknown}")
    return np.array([SKILLS.index(EXPERT_SKILL[name]) for name in names])[np.asarray(phase, int)]


def agreement(skills, expert):
    """Per hand: the share of frames whose skill label is the expert's skill, per expert skill its frames and how many
    of them carry its label, and the frame each skill's label starts minus the frame the expert's starts (skills both
    have); `skills` and `expert` (n, 2) SKILLS indices (left, right)."""
    if skills.shape != expert.shape:
        raise ValueError(f"{len(skills)} labelled frames, {len(expert)} expert steps")
    out = {}
    for j, hand in enumerate(HANDS):
        ours, theirs = skills[:, j], expert[:, j]
        by_skill, starts = {}, {}
        for k, name in enumerate(SKILLS):
            a, b = np.flatnonzero(ours == k), np.flatnonzero(theirs == k)
            if len(b):
                by_skill[name] = [len(b), int(np.sum(ours[b] == k))]
            if len(a) and len(b):
                starts[name] = int(a[0] - b[0])
        out[hand] = dict(share=float(np.mean(ours == theirs)), by_skill=by_skill, start_offset=starts)
    return out


def expert_agreement(hdf5, quality, skills):
    """agreement() of an episode's skill labels with its recorded expert steps, None before expert v7."""
    phase = read_phase(hdf5)
    if phase is None:
        return None
    names = quality.get("phases") or json.loads(Path(hdf5).with_suffix(".json").read_text())["phases"]
    return agreement(skills, expert_skills(phase, names))


def layout_path(layouts, quality):
    return Path(layouts) / quality["config_name"] / str(quality["layout_seed"]) / quality["layout_file"]


def episode_labels(hdf5, quality, layouts):
    """(n, 3) labels and the meta/subtasks.json entry of one episode (without its index)."""
    poses, grip, joints, gen = read_episode(hdf5, layout_path(layouts, quality))
    n = quality["frames"]
    if len(grip) != n:
        raise ValueError(f"{hdf5}: {len(grip)} frames recorded, {n} in its sidecar")
    subtask, left, right, (whole, hands) = segment(poses, grip, joints, gen["hand"])
    text = instructions(gen)
    entry = dict(
        source_hand=gen["hand"],
        subtasks=[dict(s, **text[s["name"]]) for s in spans(whole, SUBTASKS, n)],
        skills={
            hand: spans(hands[hand], ["present" if s == "pour" and hand != gen["hand"] else s for s in SUBTASKS], n)
            for hand in HANDS
        },
    )
    return np.stack([subtask, left, right], axis=1).astype(np.int64), entry


def report(args):
    bad = 0
    for sidecar in sorted(args.run.glob("raw/seed*/episode_*.json")):
        quality = json.loads(sidecar.read_text())
        if not quality["accepted"] or not sidecar.with_suffix(".hdf5").is_file():
            continue
        try:
            _, entry = episode_labels(sidecar.with_suffix(".hdf5"), quality, args.layouts)
        except ValueError as err:
            bad += 1
            print(f"{sidecar.parent.name}/{sidecar.stem} FAILED: {err}")
            continue
        cuts = " ".join(f"{s['name']}@{s['start']}" for s in entry["subtasks"])
        print(f"{sidecar.parent.name}/{sidecar.stem} {quality['frames']} frames, source {entry['source_hand']}: {cuts}")
    if bad:
        sys.exit(f"{bad} episodes could not be segmented")


def agree(args):
    frames = {hand: [0, 0] for hand in HANDS}
    by_skill = {name: [0, 0] for name in SKILLS}
    offsets = {name: [] for name in SKILLS}
    episodes, old, bad = [], 0, 0
    for sidecar in sorted(p for run in args.run for p in run.glob("raw/seed*/episode_*.json")):
        quality, hdf5 = json.loads(sidecar.read_text()), sidecar.with_suffix(".hdf5")
        if not quality["accepted"] or not hdf5.is_file():
            continue
        name = f"{sidecar.parents[2].name}/{sidecar.parent.name}/{sidecar.stem}"
        try:
            labels, _ = episode_labels(hdf5, quality, args.layouts)
            result = expert_agreement(hdf5, quality, labels[:, 1:])
        except ValueError as err:
            bad += 1
            print(f"{name} FAILED: {err}")
            continue
        if result is None:
            old += 1
            continue
        for hand in HANDS:
            r = result[hand]
            frames[hand][0] += len(labels)
            frames[hand][1] += sum(same for _, same in r["by_skill"].values())
            for skill, (n, same) in r["by_skill"].items():
                by_skill[skill][0] += n
                by_skill[skill][1] += same
            for skill, offset in r["start_offset"].items():
                offsets[skill].append(offset)
        episodes.append(dict(episode=name, **{hand: round(result[hand]["share"], 4) for hand in HANDS}))
    if not episodes:
        sys.exit(f"no accepted episode with recorded expert steps ({old} without, {bad} failed)")
    share = {hand: f / n for hand, (n, f) in frames.items()}
    summary = dict(
        episodes=len(episodes),
        without_expert_steps=old,
        failed=bad,
        frames_agree=share,
        skill_agree={s: same / n for s, (n, same) in by_skill.items() if n},
        start_offset={
            s: dict(median=float(np.median(v)), abs_p90=float(np.quantile(np.abs(v), 0.9)), n=len(v))
            for s, v in offsets.items()
            if v
        },
        expert_skill=EXPERT_SKILL,
        worst=sorted(episodes, key=lambda e: min(e[h] for h in HANDS))[:10],
    )
    print(f"{len(episodes)} episodes ({old} without expert steps, {bad} failed): skill labels agree with the expert's")
    print("  frames: " + ", ".join(f"{hand} {v:.1%}" for hand, v in share.items()))
    print("  per expert skill: " + ", ".join(f"{s} {v:.1%}" for s, v in summary["skill_agree"].items()))
    print("  label start - expert start (frames, median / 90th pct of |.|):")
    for s, v in summary["start_offset"].items():
        print(f"    {s}: {v['median']:+.0f} / {v['abs_p90']:.0f} ({v['n']} hand-episodes)")
    for e in summary["worst"][:5]:
        print(f"  lowest: {e['episode']} left {e['left']:.1%} right {e['right']:.1%}")
    if args.json:
        args.json.write_text(json.dumps(dict(summary, per_episode=episodes), indent=1) + "\n")


def add_columns(path, labels):
    """Append FEATURES to one data/ parquet file from {episode_index: (n, 3) labels}."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    if set(FEATURES) & set(table.column_names):
        raise ValueError(f"{path} is already labelled")
    episode, frame = table.column("episode_index").to_numpy(), table.column("frame_index").to_numpy()
    values = np.empty((len(episode), len(FEATURES)), np.int64)
    for e in np.unique(episode):
        rows = episode == e
        values[rows] = labels[int(e)][frame[rows]]
    for k, name in enumerate(FEATURES):
        table = table.append_column(name, pa.array(values[:, k], pa.int64()))
    meta = dict(table.schema.metadata or {})
    if b"huggingface" in meta:
        hf = json.loads(meta[b"huggingface"])
        hf.setdefault("info", {}).setdefault("features", {}).update(
            {name: {"dtype": "int64", "_type": "Value"} for name in FEATURES}
        )
        meta[b"huggingface"] = json.dumps(hf).encode()
        table = table.replace_schema_metadata(meta)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return values


def stats_like(template, values):
    """Stats of `values` with the keys (and list shape) of another int feature's entry in meta/stats.json."""
    v = values.astype(np.float64)
    out = {}
    for key in template:
        if key == "count":
            out[key] = [int(len(v))]
        elif key in ("min", "max", "mean", "std"):
            out[key] = [float(getattr(np, key)(v))]
        elif key.startswith("q") and key[1:].isdigit():
            out[key] = [float(np.quantile(v, int(key[1:]) / 100))]
    return out


def label(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = args.dataset.resolve()
    quality = json.loads((dataset / "collection_quality.json").read_text())
    info_path, stats_path = dataset / "meta/info.json", dataset / "meta/stats.json"
    info = json.loads(info_path.read_text())
    if set(FEATURES) & set(info["features"]):
        raise SystemExit(f"{dataset} is already labelled")
    labels, episodes = {}, []
    for index, q in enumerate(quality):
        try:
            labels[index], entry = episode_labels(q["raw"], q, args.layouts)
            agreed = expert_agreement(q["raw"], q, labels[index][:, 1:])
        except ValueError as err:
            raise SystemExit(f"episode {index} ({q['raw']}): {err}") from None
        if agreed:
            entry["expert_agreement"] = {hand: round(agreed[hand]["share"], 4) for hand in HANDS}
        episodes.append(dict(episode_index=index, **entry))
    columns = [add_columns(p, labels) for p in sorted((dataset / "data").rglob("*.parquet"))]
    values = np.concatenate(columns)
    for name in FEATURES:
        info["features"][name] = {"dtype": "int64", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info, indent=4) + "\n")
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text())
        template = stats.get("frame_index") or {"min": 0, "max": 0, "mean": 0, "std": 0, "count": 0}
        for k, name in enumerate(FEATURES):
            stats[name] = stats_like(template, values[:, k])
        stats_path.write_text(json.dumps(stats, indent=4) + "\n")
    meta = dict(
        subtasks=list(SUBTASKS),
        skills=list(SKILLS),
        skill_text=SKILL_TEXT,
        features={name: "index into " + ("subtasks" if name == "subtask_index" else "skills") for name in FEATURES},
        rules=dict(
            closed=CLOSED,
            open_full=OPEN_FULL,
            lift_m=LIFT_M,
            tilt_deg=TILT_DEG,
            descent_m=DESCENT_M,
            carry_frames=CARRY_FRAMES,
            still_rad=STILL_RAD,
        ),
        source="scripts/datagen/pour_phases.py (from each episode's privileged cup poses and gripper commands)",
        episodes=episodes,
    )
    if any("expert_agreement" in e for e in episodes):
        meta["expert_skill"] = EXPERT_SKILL
    (dataset / "meta/subtasks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    loaded = LeRobotDataset(info.get("repo_id") or dataset.name, root=dataset)
    for index in range(loaded.num_episodes):
        start = int(loaded.meta.episodes[index]["dataset_from_index"])
        n = len(labels[index])
        for relative in sorted({0, n // 3, n // 2, (2 * n) // 3, n - 1}):
            frame = loaded[start + relative]
            got = [int(frame[name]) for name in FEATURES]
            if int(frame["episode_index"]) != index or got != labels[index][relative].tolist():
                raise SystemExit(f"episode {index} frame {relative}: reloaded {got}, wrote {labels[index][relative]}")
    print(f"Labelled {len(episodes)} episodes / {len(values)} frames: {dataset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="segment a run's accepted raw episodes")
    rep.add_argument("--run", type=Path, required=True, help="run_batch.py output (raw/seed*/)")
    rep.add_argument("--layouts", type=Path, required=True, help="Assets/Eval_Layout/RoboDojo of the run")
    lab = sub.add_parser("label", help="add the labels to an export.py dataset")
    lab.add_argument("dataset", type=Path)
    lab.add_argument("--layouts", type=Path, required=True, help="Assets/Eval_Layout/RoboDojo of the runs")
    agr = sub.add_parser("agree", help="cross-check the skill labels against the expert's recorded steps (v7 on)")
    agr.add_argument("--run", type=Path, action="append", required=True, help="run_batch.py output; repeatable")
    agr.add_argument("--layouts", type=Path, required=True, help="Assets/Eval_Layout/RoboDojo of the runs")
    agr.add_argument("--json", type=Path, help="write the summary and per-episode shares here")
    args = parser.parse_args()
    dict(report=report, label=label, agree=agree)[args.command](args)


if __name__ == "__main__":
    main()
