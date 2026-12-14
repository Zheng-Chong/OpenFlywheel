#!/usr/bin/env python3
"""Visual-only target zone pad for g1d_push_block_to_zone (`Assets/Object/Blocks/Geometry/block_zone/00000/`).

Placed in the layout's `Geometry` section with `physics: {"collision": False}` so pushing a wood
block into the zone NEVER snags, tips, or slides the target marker (unlike a dynamic 1 mm Rigid card).

Usage:
    python scripts/objects/make_block_zone.py [GEOMETRY_DIR]  # default Assets/Object/Blocks/Geometry
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import traceback
import uuid

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.objects import block_intermediate as bi  # noqa: E402

GEOMETRY_DIR = ROOT / "Assets/Object/Blocks/Geometry"
CATEGORY, INDEX = bi.ZONE
PAD = bi.ZONE_SIZE  # (0.090, 0.090, 0.0006) m
PX_PER_M = 10000  # 10 px/mm -> 900 x 900 px
FILL_BG = "#7AD0BC"
RING_FILL = "#A6E4D4"
BORDER_COLOR = "#085F4B"
CROSS_COLOR = "#0B7A62"


def draw() -> Image.Image:
    """Render crisp high-contrast teal push target zone texture readable at 640x480 cam_head (~50 px wide)."""
    w_px, h_px = round(PAD[0] * PX_PER_M), round(PAD[1] * PX_PER_M)
    img = Image.new("RGB", (w_px, h_px), FILL_BG)
    d = ImageDraw.Draw(img)
    inset = round(0.002 * PX_PER_M)
    # Thick outer border (~2.7 px at cam_head 640x480 so it never washes out on bright tabletops)
    d.rectangle([inset, inset, w_px - inset, h_px - inset], outline=BORDER_COLOR, width=48)
    # Bold corner L-brackets for clear top-down/wrist localization
    arm = round(0.020 * PX_PER_M)
    b_in = round(0.011 * PX_PER_M)
    corners = [
        ((b_in, b_in + arm), (b_in, b_in), (b_in + arm, b_in)),
        ((w_px - b_in - arm, b_in), (w_px - b_in, b_in), (w_px - b_in, b_in + arm)),
        ((b_in, h_px - b_in - arm), (b_in, h_px - b_in), (b_in + arm, h_px - b_in)),
        ((w_px - b_in - arm, h_px - b_in), (w_px - b_in, h_px - b_in), (w_px - b_in, h_px - b_in - arm)),
    ]
    for p0, p1, p2 in corners:
        d.line([p0, p1, p2], fill=BORDER_COLOR, width=36)
    # Center acceptance circle (diameter = 2 * PUSH_STRICT_RADIUS = 50 mm) with high-contrast ring & crosshair
    r = bi.PUSH_STRICT_RADIUS * PX_PER_M
    cx, cy = w_px / 2.0, h_px / 2.0
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RING_FILL, outline=CROSS_COLOR, width=24)
    tick = round(0.009 * PX_PER_M)
    d.line([(cx - tick, cy), (cx + tick, cy)], fill=BORDER_COLOR, width=16)
    d.line([(cx, cy - tick), (cx, cy + tick)], fill=BORDER_COLOR, width=16)
    return img


def description(uid: str) -> dict:
    return {
        "uuid": uid,
        "caption": {
            "color": ["teal", "green-bordered square", "light mint"],
            "material": ["printed mat", "flat target zone"],
            "size": ["9 cm square", "flush with table"],
            "name": ["target zone", "teal target zone", "push zone"],
            "shape": ["flat square", "target box"],
            "function": ["where to push a block", "non-colliding push target zone"],
        },
        "description": [
            "flat 9 cm teal-bordered target zone flush on the tabletop",
            "visual push target zone with corner brackets and center ring",
            "square target zone where the wood block should be pushed",
        ],
    }


def main(geometry_dir: str | Path = GEOMETRY_DIR) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_pattern_cards as mpc
    import make_plastic_cups as pc

    (box_pts, _), _, _ = mpc.card_meshes(PAD)
    d = Path(geometry_dir) / CATEGORY / f"{INDEX:05d}"
    d.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"openflywheelflywheel/geometry/{CATEGORY}/{INDEX}"))
    picture = draw()
    picture.save(d / "zone.png")
    mpc.write_usdz(d / "object.usdz", picture, PAD, f"textures/{CATEGORY}_{INDEX:05d}.png")
    meta = pc.metadata(uid, dict(pts=box_pts, faces=[], contact_r=float(PAD[0] / 2)), 0.0, np.zeros(3))
    meta["geometry"]["faces"] = 6
    meta["physics"]["collision"] = False
    (d / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False))
    (d / "description.json").write_text(json.dumps(description(uid), indent=4))
    print(f"{d}: {PAD} m visual-only Geometry target zone")
    sys.stdout.flush()


if __name__ == "__main__":
    mpc_mod = None
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else GEOMETRY_DIR)
    except Exception:
        mpc_mod = sys.modules.get("make_pattern_cards")
        if mpc_mod is None or mpc_mod.mp.APP is None:
            raise
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    mpc_mod = sys.modules.get("make_pattern_cards")
    if mpc_mod is not None and mpc_mod.mp.APP is not None:
        mpc_mod.mp.APP.close()
