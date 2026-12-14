"""g1d_pick_anything (按名称拿起任意物体): the object pool, the layouts and the instruction names.

The pool is every named rigid object of the shared asset library the Dex1-1 jaw can take from the top (POOL_RULES),
at most GROUP_CAP of one asset category with one simplest name (so 48 colours of each FMB peg do not crowd out
everything else), written to POOL (pick_anything_pool.json, committed: the layouts must not change with the library).
An object's family is its description.json names.category (cup, bottle, toy, ...).
A layout puts one pool object (label target) and DISTRACTORS other pool objects (distractor_<j>) on the table; layout
i of every seed folder targets POOL_ORDER[i mod len(pool)], so a folder of len(pool) layouts covers each object once.
With probability SAME_FAMILY one or two distractors are of the target's family (two cups, two bottles), so only the
target's more detailed names (colour, material, shape) tell it apart. Instructions use the names of the target that no
other object on the table has and that are not part of another's name (usable_names).

    python scripts/objects/pick_anything.py pool --assets Assets    # rewrite POOL from the library
"""

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from env.global_configs import OBJECT_LIBRARIES  # noqa: E402

POOL = Path(__file__).with_name("pick_anything_pool.json")
POOL_R80 = Path(__file__).with_name("pick_anything_pool_r80.json")
POOL_AFFORDANCE_R96 = Path(__file__).with_name("dex1_affordance_pool_r96.json")
LIBRARIES = OBJECT_LIBRARIES
# categories of the libraries the platform's registrations mark noncommercial (geniesim CC-BY-NC-SA-4.0,
# partnet_mobility)
NONCOMMERCIAL = ("geniesim_", "partnet_")
_NONCOMMERCIAL_LIC_RE = re.compile(r"(?:^|[^a-z])nc(?:[^a-z]|$)|non-?commercial")
# metres: the narrow horizontal side within the jaw (95 mm open, opened GRASP_CLEAR 25 mm wider than the side,
# scripted_demo.pad_open) and above the pads' 15 mm; height between a flat piece the fingertips catch and what tips
# over; mass below RigidObject's 0.5 kg cap
POOL_RULES = dict(width=(0.015, 0.068), height=(0.02, 0.20), long=0.22, mass=0.5, slender=6.0)
# Expanded Dex1-1 affordance candidate pool rules (D3): admits wider tabletop objects (up to 150 mm narrow side)
# that have local graspable features <= 70 mm (handles, rims, necks, protrusions) discovered & physics-verified by
# Stage 1+2 affordance annotation (scripts/objects/affordance.py + verify_affordance_sim.py).
AFFORDANCE_POOL_RULES = dict(width=(0.010, 0.150), height=(0.012, 0.260), long=0.280, mass=0.50, slender=None)
GROUP_CAP = 4
# Parametric / recolor variant categories whose members share one base mesh across colours or discrete scales
# (FMB pegs: 48 colour/size variants per peg shape; Blocks wood_block_* / RoboDojo cube & small_cube: 8-10 colours
# per block). All other categories are capped per (cat, name, 1mm sorted-footprint+height size bucket) so identical-
# geometry variants are still capped while distinct objects in coarse-grained commercial libraries (GSO, Objaverse,
# RoboCasa, SimReady, Palatial, THOR, USDCraft, PolyHaven, Video2Data) are not over-pruned.
VARIANT_PREFIXES = ("fmb_peg_", "wood_block_")
VARIANT_CATEGORIES = frozenset({"cube", "small_cube"})
DISTRACTORS = (3, 5)  # objects besides the target
SAME_FAMILY = 0.5
# m, env frame of the g1d office: the target where the hands grip well (g1d_general_pickup's layouts, y -0.48 ..
# -0.33, gave 100% expert success; blocks further out than |x| 0.19 or y -0.37 were gripped at the edge of reach,
# build_asset.SCATTER_X/Y), the distractors around it. |x| at least TARGET_MID_GAP and y above -0.47: within 7 cm
# of the midline and nearer than -0.46 the expert gripped 44% and 47% against 72-80% elsewhere (gpu-node, 11-11, 67)
TARGET_X, TARGET_Y, TARGET_MID_GAP = (-0.19, 0.19), (-0.47, -0.36), 0.04
SPREAD_X, SPREAD_Y = (-0.28, 0.28), (-0.53, -0.30)
TARGET_GAP, GAP = 0.04, 0.01  # m between footprint circles: round the target (the open fingers), between the others
# hand yaw (deg) the hand on the target's side grips best with at its spot, scripted_demo's top grasp (as
# block_patterns.grip_yaw, which needs numpy; the platform imports this): the target is turned so its narrow side
# lies across that yaw, within GRASP_YAW
GRIP_YAW_FAR, GRIP_YAW_NEAR, NEAR_Y, GRASP_YAW = 45.0, 15.0, -0.45, 20.0
# what layout() draws from; another round passes its own (scripts/datagen/pick_anything_layouts.py). scale: None, or
# f(rng, obj) -> the object's uniform scale
SPEC = dict(target_x=TARGET_X[1], target_y=TARGET_Y, mid_gap=TARGET_MID_GAP, grasp_yaw=GRASP_YAW,
            same_family=SAME_FAMILY, scale=None)  # fmt: skip
TEMPLATES = {
    "zh": ("拿起{}", "把{}拿起来", "请帮我拿起桌上的{}", "抓起{}", "找到{}并把它拿起来"),
    "en": ("Pick up the {}.", "Grab the {}.", "Lift the {} off the table.", "Find the {} and pick it up."),
}


def is_noncommercial(cat, meta=None):
    """True when `cat` belongs to a noncommercial library or `meta` carries an NC/noncommercial license."""
    if cat.startswith(NONCOMMERCIAL):
        return True
    src = (meta or {}).get("source") or {}
    for key in ("license", "source_license"):
        lic = str(src.get(key) or "").strip().lower()
        if lic and _NONCOMMERCIAL_LIC_RE.search(lic):
            return True
    return False


def scan(
    assets,
    *,
    rules=None,
    commercial_only=False,
    exclude_multi_body=False,
    exclude_unvalidated=False,
    dedup_sand3d_simready=True,
    exclude_sand3d=True,
):
    """Pool objects of the library at `assets`: [{cat, idx, family, size, mass}], one per (cat, idx) (the first
    library that has it, as env.global_configs.object_dir), sorted."""
    seen, out = set(), []
    for library in LIBRARIES:
        for meta_path in sorted((Path(assets) / "Object" / library / "Rigid").glob("*/[0-9]*/metadata.json")):
            folder = meta_path.parent
            key = (folder.parent.name, int(folder.name))
            if key in seen:
                continue
            seen.add(key)
            desc = folder / "description.json"
            if not desc.is_file() or not any((folder / f).is_file() for f in ("object.usd", "object.usdz")):
                continue
            meta = json.loads(meta_path.read_text())
            if commercial_only and is_noncommercial(key[0], meta):
                continue
            src = meta.get("source") or {}
            if exclude_multi_body and src.get("physics_kind") == "multi_body":
                continue
            if exclude_unvalidated and src.get("runtime_validated") is False:
                continue
            if exclude_sand3d and key[0].startswith("sand3d_"):
                continue
            if dedup_sand3d_simready and src.get("dataset") == "Sandflow/sand3d-simready":
                continue
            names = json.loads(desc.read_text()).get("names") or {}
            family = (names.get("category") or {}).get("en")
            physics = meta.get("physics") or {}
            size, mass = physics.get("size"), physics.get("mass")
            if not (family and len(names.get("zh") or []) == 3 and len(names.get("en") or []) == 3 and size):
                continue
            if graspable(size, mass, rules=rules):
                out.append(dict(cat=key[0], idx=key[1], family=family, name=names["en"][0],
                                size=[round(float(s), 4) for s in size], mass=round(float(mass), 4)))  # fmt: skip
    return out


def graspable(size, mass, rules=None):
    w, d, h = size
    r = POOL_RULES if rules is None else rules
    narrow = min(w, d)
    slender = r.get("slender")
    return (
        r["width"][0] <= narrow <= r["width"][1]
        and r["height"][0] <= h <= r["height"][1]
        and max(w, d) <= r["long"]
        and (slender is None or h <= slender * narrow)
        and mass is not None
        and 0 < mass <= r["mass"]
    )


def _group_key(obj):
    """Grouping key for cap_groups: parametric same-mesh categories (FMB pegs, wooden/cube blocks) group by
    (cat, name); other categories also include their 1 mm quantized (narrow, long, height) bounding box so
    distinct objects sharing a coarse category+name (e.g. gso_consumer_goods / obja_beverage_can) stay distinct."""
    cat = obj["cat"]
    if cat.startswith(VARIANT_PREFIXES) or cat in VARIANT_CATEGORIES:
        return (cat, obj["name"])
    sz = obj.get("size")
    if sz and len(sz) == 3:
        skey = (
            round(min(float(sz[0]), float(sz[1])), 3),
            round(max(float(sz[0]), float(sz[1])), 3),
            round(float(sz[2]), 3),
        )
        return (cat, obj["name"], skey)
    return (cat, obj["name"])


def cap_groups(objects, cap=GROUP_CAP):
    """At most `cap` objects of each same-mesh variant group (parametric FMB pegs / blocks by category and name;
    other categories by category, simplest name and 1 mm bounding-box size), spread evenly over its sorted members."""
    if cap is None:
        return sorted(objects, key=lambda o: (o["cat"], o["idx"]))
    if cap <= 0:
        return []
    by = {}
    for o in objects:
        by.setdefault(_group_key(o), []).append(o)
    out = []
    for members in by.values():
        members = sorted(members, key=lambda o: (o["cat"], o["idx"]))
        step = max(1, len(members) / cap)
        out += [members[int(i * step)] for i in range(min(cap, len(members)))]
    return sorted(out, key=lambda o: (o["cat"], o["idx"]))


def load_pool(path=POOL):
    return json.loads(Path(path).read_text())["objects"]


def commercial(pool):
    """The pool objects of commercially usable libraries: not of a NONCOMMERCIAL one."""
    return [o for o in pool if not o["cat"].startswith(NONCOMMERCIAL)]


def pool_order(pool):
    """The target order of layout i (mod len(pool)): one fixed shuffle, so any run of layouts mixes the families."""
    order = list(range(len(pool)))
    random.Random("g1d_pick_anything").shuffle(order)
    return order


def radius(obj):
    return math.hypot(*obj["size"][:2]) / 2


def layout(rng, index, entry, pool=None, spec=SPEC):
    """Rigid section of layout `index`: {cat: [entry(cat, idx, label, xy, yaw)]}, the target and its distractors
    (entry(..., yaw, scale) when `spec` scales them)."""
    pool = pool or load_pool()
    target = pool[pool_order(pool)[index % len(pool)]]
    same = [o for o in pool if o["family"] == target["family"] and o is not target]
    count = rng.randint(*DISTRACTORS)
    picked = []
    if same and rng.random() < spec["same_family"]:
        picked += rng.sample(same, min(len(same), rng.choice((1, 2))))
    families = {target["family"]}
    for o in rng.sample(pool, len(pool)):
        if len(picked) >= count:
            break
        if o["family"] not in families:
            picked.append(o)
            families.add(o["family"])
    scales = [spec["scale"](rng, o) for o in [target, *picked]] if spec["scale"] else None
    for attempt in range(200):
        spots = place(rng, target, picked, spec, scales)
        if spots:
            break
        if attempt % 20 == 19 and len(picked) > DISTRACTORS[0]:
            picked.pop()  # large objects: one fewer
            if scales:
                scales.pop()
    else:
        raise RuntimeError(f"no room for pick_anything layout {index}")
    rigid = {}
    for j, (obj, xy) in enumerate(zip([target, *picked], spots)):
        label = "target" if j == 0 else f"distractor_{j - 1}"
        yaw = target_yaw(rng, obj, xy, spec["grasp_yaw"]) if j == 0 else rng.uniform(0.0, 360.0)
        args = (obj["cat"], obj["idx"], label, xy, yaw) + ((scales[j],) if scales else ())
        rigid.setdefault(obj["cat"], []).append(entry(*args))
    return rigid


def grip_yaw(x, y):
    return (GRIP_YAW_FAR if y > NEAR_Y else GRIP_YAW_NEAR) * (1 if x > 0 else -1)


def target_yaw(rng, obj, xy, within=GRASP_YAW):
    """deg: the object turned so its narrow horizontal side (local X or Y) lies along grip_yaw at `xy`, within
    `within`, either way round."""
    across = 0.0 if obj["size"][0] <= obj["size"][1] else -90.0
    return grip_yaw(*xy) + across + rng.uniform(-within, within) + 180.0 * rng.randrange(2)


def place(rng, target, others, spec=SPEC, scales=None):
    """Footprint centres [target, *others] within their areas (the target's from `spec`), apart by TARGET_GAP round
    the target and GAP between the others; None if one finds no room in 300 tries."""
    scales = scales or [1.0] * (1 + len(others))
    x = rng.uniform(spec["mid_gap"], spec["target_x"]) * rng.choice((-1, 1))
    spots = [(x, rng.uniform(*spec["target_y"]))]
    placed = [(spots[0], radius(target) * scales[0])]
    for obj, s in zip(others, scales[1:]):
        r = radius(obj) * s
        for _ in range(300):
            xy = (rng.uniform(*SPREAD_X), rng.uniform(*SPREAD_Y))
            gaps = [math.dist(xy, q) - r - rq for q, rq in placed]
            if gaps[0] >= TARGET_GAP and all(g >= GAP for g in gaps[1:]):
                break
        else:
            return None
        spots.append(xy)
        placed.append((xy, r))
    return spots


def usable_names(own, others):
    """Of `own` names (category first, then simple to detailed), those no other object's name equals or contains;
    else the most detailed one (unique across the library, scripts/objects/object_names.py check)."""
    theirs = [n for names in others for n in names]
    keep = [n for n in own if not any(n == t or n in t for t in theirs)]
    return keep or [own[-1]]


def instruction(rng, names):
    """One instruction: a language, one of its usable names (category first .. most detailed) and a template.
    `names`: {lang: usable names}."""
    lang = rng.choice(sorted(names))
    return rng.choice(TEMPLATES[lang]).format(rng.choice(names[lang]))


# Categories (or "<cat>/<idx:05d>" ids) later rounds leave out of the target and distractor draws, and the tasks they
# leave them out of ("*": every task drawing from this pool: pick, place, put, sort, handover; user 11-19). Accepted /
# recorded in round 1 of place | put anything (docs/place-anything-r2-supports.md「r1 的失败分布」): auto parts
# sand3d_vehicle 0/87 | 1/89, out everywhere (the car parts filed under other categories, two fuses, a relay, a shaped
# hose, an idler pulley and a chain tensioner, stay: 130/235 | 142/243); game controllers 0/34 | 12/32 and hammers
# 1/41 | 21/43, out of place only (they put fine). Rounds drawn before keep them.
# Release #80 Phase 1 smoke + isolated 2-trial retest (5090 Slurm jobs 20071, 20152; Dex1-1 19D wholebody):
# thor_apple/00021 (0/3, unstable/rolls on settle 3/3), thor_egg/00007 (0/3, rolls/fails settle 2/3 & 0/1 grasp),
# gso_action_figure/00002 (0/3, irregular geometry fails top grasp 2/2 + skipped 1/1).
EXCLUDED = {
    "sand3d_vehicle": "*",
    "game_controller": ("g1d_place_anything",),
    "hammer": ("g1d_place_anything",),
    "thor_apple/00021": "*",
    "thor_egg/00007": "*",
    "gso_action_figure/00002": "*",
}


def excluded(task=None):
    """What EXCLUDED leaves out for `task` (None: only what every task leaves out)."""
    return {k for k, tasks in EXCLUDED.items() if tasks == "*" or task in tasks}


def usable(pool, task=None):
    """The pool without the objects EXCLUDED leaves out for `task`, by category or by id."""
    out = excluded(task)
    return [o for o in pool if o["cat"] not in out and f"{o['cat']}/{o['idx']:05d}" not in out]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool", help="rewrite a pick_anything pool JSON from an asset library")
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, default=POOL, help=f"output pool JSON (default {POOL.name})")
    p.add_argument("--commercial", action="store_true", help="keep only commercially usable objects")
    p.add_argument(
        "--affordance-rules",
        action="store_true",
        help="use expanded Dex1-1 affordance candidate bounds (D3: narrow 10-150 mm, h 12-260 mm, long <= 280 mm)",
    )
    p.add_argument("--exclude-multi-body", action="store_true", help="exclude source.physics_kind == 'multi_body'")
    p.add_argument("--exclude-unvalidated", action="store_true", help="exclude source.runtime_validated == False")
    p.add_argument(
        "--dedup-sand3d-simready",
        action="store_true",
        default=True,
        help="exclude low-fidelity Sandflow/sand3d-simready 64-vertex hull duplicates (default: enabled)",
    )
    p.add_argument(
        "--keep-sand3d-simready",
        action="store_true",
        help="keep Sandflow/sand3d-simready duplicates instead of using original textured SimReady assets",
    )
    p.add_argument("--release", type=int, default=None, help="asset library release number to record in metadata")
    args = parser.parse_args()
    dedup_s3d = not args.keep_sand3d_simready
    rules = AFFORDANCE_POOL_RULES if args.affordance_rules else POOL_RULES
    found = scan(
        args.assets,
        rules=rules,
        commercial_only=args.commercial,
        exclude_multi_body=args.exclude_multi_body,
        exclude_unvalidated=args.exclude_unvalidated,
        dedup_sand3d_simready=dedup_s3d,
    )
    if args.commercial:
        found = commercial(found)
    pool = cap_groups(found)
    payload = dict(rules=rules, group_cap=GROUP_CAP, scanned=len(found))
    if args.commercial:
        payload["commercial_only"] = True
    if args.exclude_multi_body:
        payload["exclude_multi_body"] = True
    if args.exclude_unvalidated:
        payload["exclude_runtime_unvalidated"] = True
    if dedup_s3d:
        payload["dedup_sand3d_simready"] = True
    if args.release is not None:
        payload["release"] = args.release
    payload["objects"] = pool
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    families = len({o["family"] for o in pool})
    print(f"{len(found)} graspable named objects, {len(pool)} in {args.out} ({families} families)")


if __name__ == "__main__":
    main()
