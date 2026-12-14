#!/usr/bin/env python3
"""Row pattern cards for g1d_copy_block_row_by_card (`Assets/Object/Blocks/Rigid/block_row_card/<idx:05d>/`).

Generates one A6 landscape card per entry in `block_intermediate.ROW_PATTERNS` showing the exact
left-to-right 1D sequence of colored wood blocks resting on a ground line with a subtle left-to-right
arrow indicator. Pure-Python `draw(pattern)` runs without `pxr`; `main()` exports USDZ + metadata.

Usage:
    python scripts/objects/make_row_cards.py [RIGID_DIR]   # default Assets/Object/Blocks/Rigid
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
from scripts.objects import block_intermediate as bi, block_patterns as bp  # noqa: E402

RIGID_DIR = ROOT / "Assets/Object/Blocks/Rigid"
CATEGORY = bi.ROW_CARD_CATEGORY
CARD = (0.148, 0.105, 0.002)
MASS = 0.02
PX_PER_M = 10000
PAPER, BORDER = "#F4F1EA", "#C9C2B5"
INK, GROUND = (70, 48, 34), (156, 148, 136)

# Exact sRGB palette hex codes matching make_wood_blocks.PALETTE (index -> hex)
PALETTE_HEX = {
    0: "#8E6652",  # natural beech wood
    1: "#1673D0",  # blue
    2: "#E01E24",  # red
    3: "#E8401A",  # orange-red
    4: "#62B81E",  # green
    5: "#F5D010",  # yellow
    6: "#EE6A12",  # orange
    7: "#E43C98",  # pink
}


def draw(pattern: dict) -> Image.Image:
    """Render front-view 1D row card picture (PIL RGB, pure CPU)."""
    w_px, h_px = round(CARD[0] * PX_PER_M), round(CARD[1] * PX_PER_M)
    img = Image.new("RGB", (w_px, h_px), PAPER)
    d = ImageDraw.Draw(img)
    inset = round(0.004 * PX_PER_M)
    d.rectangle([inset, inset, w_px - inset, h_px - inset], outline=BORDER, width=4)

    pieces = pattern["pieces"]
    n = len(pieces)
    step = 0.045
    xs = [(i - (n - 1) / 2.0) * step for i in range(n)]
    polys = [bp.outline(cat, x, 0.0) for (cat, _), x in zip(pieces, xs)]
    pts = np.concatenate(polys)
    lo, hi = pts.min(0), pts.max(0)
    margin = 0.014
    scale = min((CARD[0] - 2 * margin) / max(1e-4, hi[0] - lo[0]), (CARD[1] - 2.6 * margin) / max(1e-4, hi[1] - lo[1]))
    cx_m, cz_m = (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0

    def to_px(poly):
        q = (np.asarray(poly) - np.array([cx_m, cz_m])) * scale
        return [(w_px / 2.0 + x * PX_PER_M, h_px / 2.0 - z * PX_PER_M) for x, z in q]

    # Ground line
    g_y = h_px / 2.0 - (lo[1] - cz_m) * scale + 10
    d.line([(round(margin * PX_PER_M), g_y), (w_px - round(margin * PX_PER_M), g_y)], fill=GROUND, width=6)

    for poly, (_, paint) in zip(polys, pieces):
        hex_rgb = PALETTE_HEX[paint]
        rgb = tuple(int(hex_rgb[k : k + 2], 16) for k in (1, 3, 5))
        px_poly = to_px(poly)
        d.polygon(px_poly, fill=rgb)
        d.line([*px_poly, px_poly[0]], fill=INK, width=5, joint="curve")
    return img


def description(uid: str, pattern: dict) -> dict:
    names = [bi.block_phrase(cat, paint, "en") for cat, paint in pattern["pieces"]]
    seq = ", ".join(names)
    return {
        "uuid": uid,
        "caption": {
            "color": ["off-white", "printed card"],
            "material": ["paper", "card"],
            "size": ["A6 card", "14.8 x 10.5 cm"],
            "name": ["row card", "block row card", "sequence card"],
            "shape": ["flat rectangle", "thin card"],
            "function": ["shows the left-to-right block row to copy"],
        },
        "description": [
            f"printed A6 card showing a left-to-right row of blocks: {seq}",
            f"row sequence reference card ({pattern['name']})",
        ],
    }


def main(rigid_dir: str | Path = RIGID_DIR) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_pattern_cards as mpc
    import make_plastic_cups as pc

    (box_pts, _), _, _ = mpc.card_meshes(CARD)
    for idx, pattern in enumerate(bi.ROW_PATTERNS):
        d = Path(rigid_dir) / CATEGORY / f"{idx:05d}"
        d.mkdir(parents=True, exist_ok=True)
        uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"openflywheelflywheel/rigid/{CATEGORY}/{idx}"))
        picture = draw(pattern)
        picture.save(d / "card.png")
        mpc.write_usdz(d / "object.usdz", picture, CARD, f"textures/{CATEGORY}_{idx:05d}.png")
        meta = pc.metadata(uid, dict(pts=box_pts, faces=[], contact_r=float(CARD[0] / 2)), MASS, np.zeros(3))
        meta["geometry"]["faces"] = 6
        if idx > 0:
            meta["variant_of"] = f"Rigid/{CATEGORY}/00000"
        (d / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False))
        (d / "description.json").write_text(json.dumps(description(uid, pattern), indent=4))
        print(f"{d}: {pattern['name']} ({pattern['split']}, {len(pattern['pieces'])} blocks)")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else RIGID_DIR)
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
