"""Sharpa Wave 61D wholebody X-Anything (pick / place / put_in / handover): commercial object pool screening,
grasp-primitive classification, and layout hooks.

Screens commercially usable rigid objects from a `pick_anything` pool JSON by geometry and mass
(protecting G1-D's 5 N*m wrist torque limit with the 1.31 kg Sharpa Wave hand) and tags each object with its default
grasp primitive:
    power_wrap    tall cylindrical/prismatic objects (h >= 72 mm, narrow >= 30 mm, long <= 140 mm)
    tripod_pinch  compact objects (h 36..72 mm, narrow 24..68 mm, long <= 120 mm)
    lateral       flat/elongated objects (h 24..60 mm, long >= 60 mm, narrow <= 60 mm)

Stdlib only (safe to import from platform / layout generators).

    python scripts/objects/sharpa_x_anything.py pool --pick-pool scripts/objects/pick_anything_pool_r80.json \
        --out scripts/objects/sharpa_x_anything_pool_r80.json --release 80
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from scripts.objects import handover_anything, pick_anything, place_anything  # noqa: E402

POOL = Path(__file__).with_name("sharpa_x_anything_pool.json")
POOL_R80 = Path(__file__).with_name("sharpa_x_anything_pool_r80.json")
POOL_SAFF95 = Path(__file__).with_name("sharpa_x_anything_pool_saff95.json")
RECEPTACLES_R2 = place_anything.RECEPTACLES_R2
RECEPTACLES_R80 = place_anything.RECEPTACLES_R80
RECEPTACLES_R96 = place_anything.RECEPTACLES_R96
RECEPTACLES = RECEPTACLES_R96
PRIMITIVES = ("power_wrap", "tripod_pinch", "lateral")
SAFF95_PRIMITIVES = ("power_cylindrical", "tripod_pinch", "power_spherical")

# Geometry & mass bounds for 1.31 kg Sharpa Wave on G1-D (5 N*m wrist torque limit, 5-finger side/angled grasp)
SHARPA_RULES = dict(
    mass=(0.015, 0.40),
    narrow=(0.022, 0.068),
    long_max=0.19,
    height=(0.024, 0.195),
    power_wrap=dict(height_min=0.072, narrow_min=0.030, long_max=0.14),
    tripod_pinch=dict(height_min=0.036, narrow_min=0.024, long_max=0.12),
    lateral=dict(height_min=0.024, height_max=0.060, long_min=0.060, narrow_max=0.060),
)
# Expanded SAff-95 rules directly aligned with scripts/objects/affordance_dexhand.py Stage 1 primitives
# (power_cylindrical width 45..115 mm & h>=55 mm, tripod_pinch narrow<=74 mm, power_spherical xy_span 45..105 mm).
SAFF95_RULES = dict(
    mass=(0.015, 0.45),
    narrow=(0.015, 0.095),
    long_max=0.240,
    height=(0.015, 0.260),
    slender=6.0,
    power_cylindrical=dict(height_min=0.055, narrow=(0.045, 0.095)),
    tripod_pinch=dict(narrow_max=0.074),
    power_spherical=dict(xy_span=(0.045, 0.105)),
)
SAFF95_SCALE_RULES = dict(
    width=list(SAFF95_RULES["narrow"]),
    height=list(SAFF95_RULES["height"]),
    long=SAFF95_RULES["long_max"],
    mass=list(SAFF95_RULES["mass"]),
)
SAND3D_SIMREADY_DATASET = "Sandflow/sand3d-simready"
# Uncapped by default so Release #80+ commercial asset expansion is not truncated
# (Wave 3 v1 capped at 6 per family and 112 total).
DEFAULT_FAMILY_CAP = None
DEFAULT_PRIM_CAPS = None

# Sharpa-friendly layout overrides (slightly wider clearance for 5-finger approach)
SHARPA_PICK_SPEC = dict(
    pick_anything.SPEC,
    target_x=0.19,
    target_y=(-0.47, -0.35),
    mid_gap=0.05,
    grasp_yaw=20.0,
)
SHARPA_PLACE_SPEC = dict(
    place_anything.SPEC,
    target_x=0.20,
    target_y=(-0.47, -0.35),
    mid_gap=0.05,
    receptacle_x=0.05,
    receptacle_y=(-0.44, -0.39),
)
SHARPA_HANDOVER_SPEC = dict(
    handover_anything.SPEC_L1,
    x_x=(0.10, 0.20),
    x_y=(-0.47, -0.35),
    y_x=(0.11, 0.19),
    y_y=(-0.46, -0.39),
)


def select_primitive(size, mass=None):
    """Return 'power_wrap', 'tripod_pinch', 'lateral', or None if outside Sharpa safe bounds."""
    if size is None or len(size) != 3:
        return None
    w, d, h = (float(size[0]), float(size[1]), float(size[2]))
    narrow, long_s = min(w, d), max(w, d)
    r = SHARPA_RULES
    if mass is not None:
        m = float(mass)
        if not (r["mass"][0] <= m <= r["mass"][1]):
            return None
    if not (
        r["narrow"][0] <= narrow <= r["narrow"][1] and long_s <= r["long_max"] and r["height"][0] <= h <= r["height"][1]
    ):
        return None
    pw = r["power_wrap"]
    if h >= pw["height_min"] and narrow >= pw["narrow_min"] and long_s <= pw["long_max"]:
        return "power_wrap"
    tp = r["tripod_pinch"]
    if h >= tp["height_min"] and narrow >= tp["narrow_min"] and long_s <= tp["long_max"]:
        return "tripod_pinch"
    lat = r["lateral"]
    if lat["height_min"] <= h < lat["height_max"] and long_s >= lat["long_min"] and narrow <= lat["narrow_max"]:
        return "lateral"
    return None


def screen_pool(pick_pool=None, family_cap=DEFAULT_FAMILY_CAP, prim_caps=DEFAULT_PRIM_CAPS, task=None):
    """Screen commercially usable, non-excluded objects from a pick_anything pool and tag each with its default
    Sharpa grasp primitive. Both `family_cap` and `prim_caps` default to None (no artificial cap)."""
    base = pick_anything.load_pool() if pick_pool is None else list(pick_pool)
    comm = pick_anything.usable(pick_anything.commercial(base), task)
    caps = None if prim_caps is None else dict(prim_caps)

    by_pf = {}
    for obj in comm:
        prim = select_primitive(obj.get("size"), obj.get("mass"))
        if prim is None:
            continue
        tagged = dict(obj, primitive=prim)
        by_pf.setdefault((prim, obj["family"]), []).append(tagged)

    per_prim = {p: [] for p in PRIMITIVES}
    for (prim, _family), members in sorted(by_pf.items()):
        members = sorted(members, key=lambda x: (x["cat"], x["idx"]))
        if family_cap is None:
            per_prim[prim].extend(members)
        elif family_cap > 0:
            step = max(1.0, len(members) / family_cap)
            per_prim[prim].extend(members[int(i * step)] for i in range(min(family_cap, len(members))))

    selected = []
    for prim in PRIMITIVES:
        members = sorted(per_prim[prim], key=lambda x: (x["family"], x["cat"], x["idx"]))
        if caps is None or prim not in caps or caps[prim] is None:
            selected.extend(members)
            continue
        cap = int(caps[prim])
        if cap <= 0:
            continue
        step = max(1.0, len(members) / cap)
        selected.extend(members[int(i * step)] for i in range(min(cap, len(members))))

    return sorted(selected, key=lambda x: (x["cat"], x["idx"]))


def load_pool(path=POOL):
    """Load the committed Sharpa commercial X-Anything pool."""
    return json.loads(Path(path).read_text())["objects"]


def handover_pool(pool=None):
    """Subset of the Sharpa commercial pool suitable for bimanual handover (long >= 0.09 m or height >= 0.095 m)."""
    items = load_pool() if pool is None else list(pool)
    out = []
    for obj in items:
        w, d, h = obj["size"]
        if max(w, d) >= 0.09 or h >= 0.095:
            out.append(dict(obj, shift=round(handover_anything.shift(obj["size"]), 4)))
    return out


def pool_order(pool=None):
    """Deterministic target shuffle for Sharpa X-Anything layouts."""
    items = load_pool() if pool is None else list(pool)
    order = list(range(len(items)))
    random.Random("g1d_sharpa_x_anything").shuffle(order)
    return order


def _default_entry(cat, idx, label, xy, yaw, scale=1.0):
    return {
        "category": cat,
        "category_idx": int(idx),
        "label": label,
        "default_pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), 0.0],
        "yaw_deg": round(float(yaw), 3),
        "scale": float(scale),
    }


def _default_receptacle_entry(rec, label, xy, yaw, kind=None):
    k = kind if kind is not None else next(iter(rec["geometry"]))
    geom = dict(rec["geometry"][k], kind=k, id=rec["id"])
    return {
        "category": rec["cat"],
        "category_idx": int(rec["idx"]),
        "label": label,
        "default_pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), 0.0],
        "yaw_deg": round(float(yaw), 3),
        "receptacle": geom,
    }


def pick_layout(rng, index, entry=_default_entry, pool=None, spec=SHARPA_PICK_SPEC):
    """Generate a g1d_pick_anything Rigid layout using the Sharpa commercial pool."""
    items = load_pool() if pool is None else list(pool)
    return pick_anything.layout(rng, index, entry, pool=items, spec=spec)


def place_layout(
    rng,
    index,
    entry=_default_entry,
    receptacle_entry=None,
    kind="support",
    pool=None,
    receptacles=None,
    spec=SHARPA_PLACE_SPEC,
):
    """Generate a g1d_place_anything (support) or g1d_put_anything_in (container) layout with the Sharpa pool."""
    items = load_pool() if pool is None else list(pool)
    recs = place_anything.load_receptacles(RECEPTACLES) if receptacles is None else list(receptacles)
    rec_fn = (
        (lambda rec, label, xy, yaw: _default_receptacle_entry(rec, label, xy, yaw, kind=kind))
        if receptacle_entry is None
        else receptacle_entry
    )
    return place_anything.layout(rng, index, entry, rec_fn, kind, items, recs, spec=spec)


def handover_layout(
    rng,
    index,
    entry=_default_entry,
    receptacle_entry=None,
    pool=None,
    receptacles=None,
    spec=SHARPA_HANDOVER_SPEC,
):
    """Generate a g1d_handover_anything layout with the Sharpa handover-compatible commercial pool."""
    all_items = load_pool() if pool is None else list(pool)
    ho_items = handover_pool(all_items)
    recs = place_anything.load_receptacles(RECEPTACLES) if receptacles is None else list(receptacles)
    rec_fn = (
        (lambda rec, label, xy, yaw: _default_receptacle_entry(rec, label, xy, yaw, kind=handover_anything.KIND))
        if receptacle_entry is None
        else receptacle_entry
    )
    return handover_anything.layout(rng, index, entry, rec_fn, ho_items, all_items, recs, spec=spec)


def select_primitive_saff95(size, mass=None):
    """Return 'power_cylindrical', 'tripod_pinch', 'power_spherical', or None under SAff-95 Stage 1 bounds."""
    if size is None or len(size) != 3:
        return None
    w, d, h = (float(size[0]), float(size[1]), float(size[2]))
    narrow, long_s = min(w, d), max(w, d)
    r = SAFF95_RULES
    if mass is not None:
        m = float(mass)
        if not (r["mass"][0] <= m <= r["mass"][1]):
            return None
    if not (
        r["narrow"][0] <= narrow <= r["narrow"][1]
        and long_s <= r["long_max"]
        and r["height"][0] <= h <= r["height"][1]
        and h <= r["slender"] * narrow
    ):
        return None
    pc = r["power_cylindrical"]
    if h >= pc["height_min"] and pc["narrow"][0] <= narrow <= pc["narrow"][1]:
        return "power_cylindrical"
    if narrow <= r["tripod_pinch"]["narrow_max"]:
        return "tripod_pinch"
    xy_span = 0.5 * (w + d)
    ps = r["power_spherical"]
    if ps["xy_span"][0] <= xy_span <= ps["xy_span"][1]:
        return "power_spherical"
    return None


def scan_saff95(assets, *, dedup_sand3d_simready=True, exclude_sand3d=True, cap=pick_anything.GROUP_CAP, task=None):
    """Scan commercial, runtime-validated, single-body Rigid objects aligned with Sharpa Wave Stage 1 primitives.

    Walks `pick_anything.LIBRARIES` in precedence order, deduplicates `(cat, idx)`, excludes noncommercial assets,
    `multi_body`, `runtime_validated=false`, `pick_anything.EXCLUDED`, and optionally deduplicates low-fidelity
    64-vertex `Sandflow/sand3d-simready` convex-hull duplicates.
    """
    seen, found = set(), []
    excl = pick_anything.excluded(task)
    for library in pick_anything.LIBRARIES:
        for meta_path in sorted((Path(assets) / "Object" / library / "Rigid").glob("*/[0-9]*/metadata.json")):
            folder = meta_path.parent
            cat = folder.parent.name
            idx = int(folder.name)
            key = (cat, idx)
            if key in seen:
                continue
            seen.add(key)
            if cat in excl or f"{cat}/{idx:05d}" in excl:
                continue
            desc = folder / "description.json"
            if not desc.is_file() or not any((folder / f).is_file() for f in ("object.usd", "object.usdz")):
                continue
            meta = json.loads(meta_path.read_text())
            if place_anything._is_noncommercial(cat, meta):
                continue
            src = meta.get("source") or {}
            if src.get("physics_kind") == "multi_body" or src.get("runtime_validated") is False:
                continue
            if exclude_sand3d and cat.startswith("sand3d_"):
                continue
            if dedup_sand3d_simready and src.get("dataset") == SAND3D_SIMREADY_DATASET:
                continue
            names = json.loads(desc.read_text()).get("names") or {}
            family = (names.get("category") or {}).get("en")
            physics = meta.get("physics") or {}
            size, mass = physics.get("size"), physics.get("mass")
            if not (family and len(names.get("zh") or []) == 3 and len(names.get("en") or []) == 3 and size):
                continue
            if mass is None:
                continue
            prim = select_primitive_saff95(size, mass)
            if prim is None:
                continue
            found.append(
                dict(
                    cat=cat,
                    idx=idx,
                    family=family,
                    name=names["en"][0],
                    size=[round(float(s), 4) for s in size],
                    mass=round(float(mass), 4),
                    primitive=prim,
                )
            )
    return pick_anything.cap_groups(found, cap=cap)


def write_pool(
    path=POOL,
    pick_pool=None,
    family_cap=DEFAULT_FAMILY_CAP,
    prim_caps=DEFAULT_PRIM_CAPS,
    release=None,
    source_name=None,
    receptacles=None,
):
    objects = screen_pool(pick_pool=pick_pool, family_cap=family_cap, prim_caps=prim_caps)
    counts = dict(Counter(o["primitive"] for o in objects))
    src = source_name or pick_anything.POOL.name
    rec_path = RECEPTACLES if receptacles is None else Path(receptacles)
    payload = {
        "about": f"Commercially usable Sharpa Wave X-Anything object pool screened from {src}",
        "rules": SHARPA_RULES,
        "family_cap": family_cap,
        "prim_caps": prim_caps,
        "receptacles": rec_path.name,
        "count": len(objects),
        "primitive_counts": counts,
    }
    if release is not None:
        payload["release"] = int(release)
    payload["objects"] = objects
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def write_saff95_pool(
    path=POOL_SAFF95,
    *,
    objects=None,
    assets=None,
    release=96,
    dedup_sand3d_simready=True,
    cap=pick_anything.GROUP_CAP,
    receptacles=RECEPTACLES_R96,
):
    if objects is None:
        if assets is None:
            raise ValueError("write_saff95_pool requires either `objects` or `assets`")
        objects = scan_saff95(assets, dedup_sand3d_simready=dedup_sand3d_simready, cap=cap)
    else:
        objects = sorted(objects, key=lambda x: (x["cat"], x["idx"]))
    counts = dict(Counter(o["primitive"] for o in objects))
    payload = {
        "about": (
            "Commercially usable Sharpa Wave SAff-95 high-fidelity object pool aligned with "
            "scripts/objects/affordance_dexhand.py Stage 1 primitives"
        ),
        "commercial_only": True,
        "dedup_sand3d_simready": bool(dedup_sand3d_simready),
        "group_cap": cap,
        "rules": SAFF95_RULES,
        "scale_rules": SAFF95_SCALE_RULES,
        "receptacles": Path(receptacles).name,
        "release": int(release),
        "count": len(objects),
        "primitive_counts": counts,
        "objects": objects,
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Sharpa Wave X-Anything commercial object pool tools")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool", help="Write a Sharpa commercial object pool JSON from a pick_anything pool")
    p.add_argument("--pick-pool", type=Path, default=pick_anything.POOL, help="source pick_anything pool JSON")
    p.add_argument("--out", type=Path, default=POOL, help=f"output pool JSON (default {POOL.name})")
    p.add_argument("--family-cap", type=int, default=DEFAULT_FAMILY_CAP, help="optional per-(primitive, family) cap")
    p.add_argument("--release", type=int, default=None, help="asset library release number to record in metadata")
    p.add_argument(
        "--receptacles", type=Path, default=RECEPTACLES, help=f"receptacle JSON (default {RECEPTACLES.name})"
    )

    s = sub.add_parser("saff95", help="Scan an asset library and write the Sharpa Wave SAff-95 pool JSON")
    s.add_argument("--assets", type=Path, required=True, help="Assets root directory")
    s.add_argument("--out", type=Path, default=POOL_SAFF95, help=f"output pool JSON (default {POOL_SAFF95.name})")
    s.add_argument("--release", type=int, default=96, help="asset library release number")
    s.add_argument("--keep-sand3d-simready", action="store_true", help="keep Sandflow/sand3d-simready duplicates")
    s.add_argument(
        "--receptacles", type=Path, default=RECEPTACLES_R96, help=f"receptacle JSON (default {RECEPTACLES_R96.name})"
    )

    args = parser.parse_args()
    if args.cmd == "pool":
        src_objects = pick_anything.load_pool(args.pick_pool)
        payload = write_pool(
            path=args.out,
            pick_pool=src_objects,
            family_cap=args.family_cap,
            release=args.release,
            source_name=args.pick_pool.name,
            receptacles=args.receptacles,
        )
        print(f"Wrote {payload['count']} objects to {args.out}: {payload['primitive_counts']}")
    elif args.cmd == "saff95":
        payload = write_saff95_pool(
            path=args.out,
            assets=args.assets,
            release=args.release,
            dedup_sand3d_simready=not args.keep_sand3d_simready,
            receptacles=args.receptacles,
        )
        print(f"Wrote {payload['count']} SAff-95 objects to {args.out}: {payload['primitive_counts']}")


if __name__ == "__main__":
    main()
