"""The wrist close-up camera list is the one used for embodiment preview images."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_default_views_cover_the_preview_images():
    views = json.loads((HERE / "wrist_closeup_views.json").read_text())
    by_name = {view["name"]: view for view in views}
    assert {"dorsal", "left", "right"} <= set(by_name)
    for name in ("dorsal", "left", "right"):
        view = by_name[name]
        assert view["side"] in ("left", "right")
        assert len(view["dir"]) == 3
        assert float(view["dist"]) > 0.0
    script = (HERE / "render_wrist_closeups.py").read_text()
    assert "set_clipping_range(CLIP_NEAR, CLIP_FAR)" in script
    assert "CLIP_NEAR = 0.01" in script
    assert "get_rgba()" in script
    assert "RESOLUTION = (512, 512)" in script
