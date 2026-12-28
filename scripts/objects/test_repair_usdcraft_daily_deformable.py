"""CPU unit tests for `scripts/objects/repair_usdcraft_daily_deformable.py`."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_usdcraft_daily_deformable as repair  # noqa: E402

SAMPLE_USDA = """#usda 1.0
(
    defaultPrim = "Asset"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "Asset"
{
    def Mesh "Body"
    {
        float3[] extent = [(-0.25, -0.15, 0.0), (0.25, 0.15, 0.12)]
    }
    def Scope "Looks"
    {
        def Material "Mat"
        {
            def Shader "BaseColorTexture"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/fabric_color.png@
            }
            def Shader "RoughnessTexture"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/fabric_roughness.png@
            }
        }
    }
}
"""


def _make_sample_object(root: Path, oid: str = "Deformable/usdcraft_daily_abaya/00001") -> Path:
    obj_dir = root / "Object" / "RoboDojo" / oid
    obj_dir.mkdir(parents=True, exist_ok=True)
    (obj_dir / "object.usda").write_text(SAMPLE_USDA, encoding="utf-8")
    meta = {
        "uuid": "test-uuid-1",
        "source": {
            "dataset": "nvidia/USDCraft-Daily-10K",
            "revision": "e0ea60db29f6b41b7a89e2e029eadaefdc95aae9",
            "object": "deformable/F01_apparel_wearables/V1354_abaya/02_sample",
            "object_id": "ds3_V1354_02",
            "runtime_validated": False,
        },
        "runtime_ready": False,
    }
    (obj_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return obj_dir


def test_normalize_texture_relpath_blocks_traversal():
    assert repair.normalize_texture_relpath("./textures/a.png") == "textures/a.png"
    assert repair.normalize_texture_relpath("textures//sub/b.png") == "textures/sub/b.png"
    bad_paths = (
        "",
        "/etc/passwd",
        "../secret.png",
        "textures/../../x.png",
        "https://example.com/a.png",
        "$ASSETS/a.png",
    )
    for bad in bad_paths:
        with pytest.raises(ValueError):
            repair.normalize_texture_relpath(bad)
    # Valid 3D and planar-cloth 2D extents accepted; degenerate [0, 0, 0] or negative rejected
    assert repair.is_valid_size([0.5, 0.3, 0.12]) is True
    assert repair.is_valid_size([1.7, 1.0, 0.0]) is True
    assert repair.is_valid_size([0.0, 0.0, 0.0]) is False
    assert repair.is_valid_size([-0.1, 0.2, 0.3]) is False


def test_inspect_usda_fallback_detects_missing_textures_and_bbox(tmp_path):
    obj_dir = _make_sample_object(tmp_path)
    info = repair.inspect_usd_file(obj_dir / "object.usda", use_pxr=False)
    assert info["ok"] is True
    assert info["size_m"] == [0.5, 0.3, 0.12]
    assert info["texture_refs"] == ["textures/fabric_color.png", "textures/fabric_roughness.png"]
    assert info["missing_textures"] == ["textures/fabric_color.png", "textures/fabric_roughness.png"]
    assert info["unresolved_dependencies"] == ["textures/fabric_color.png", "textures/fabric_roughness.png"]


def test_repair_object_from_local_source_restores_zero_unresolved_and_updates_metadata(tmp_path):
    obj_dir = _make_sample_object(tmp_path)
    mirror = tmp_path / "local_hf"
    tex_src = mirror / "deformable/F01_apparel_wearables/V1354_abaya/02_sample/physx/textures"
    tex_src.mkdir(parents=True)
    (tex_src / "fabric_color.png").write_bytes(b"PNG_COLOR_DATA")
    (tex_src / "fabric_roughness.png").write_bytes(b"PNG_ROUGH_DATA")

    res = repair.repair_object(
        obj_dir,
        local_source_root=mirror,
        inspect_fn=lambda p: repair.inspect_usd_file(p, use_pxr=False),
    )
    assert res["ok"] is True
    assert res["fetched_count"] == 2
    assert res["failed_fetches"] == []
    assert res["missing_before"] == ["textures/fabric_color.png", "textures/fabric_roughness.png"]
    assert res["missing_after"] == []
    assert res["unresolved_after"] == []
    assert res["zero_unresolved"] is True
    assert res["size_m"] == [0.5, 0.3, 0.12]
    assert res["assets_complete"] is True
    # runtime_validated is still False, so runtime_ready must remain conservatively False
    assert res["runtime_ready"] is False

    meta = json.loads((obj_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["physics"]["size"] == [0.5, 0.3, 0.12]
    assert meta["geometry"]["aligned_bbox"]["extents"] == [0.5, 0.3, 0.12]
    assert meta["texture_audit"] == {"referenced": 2, "missing": 0, "unresolved": 0, "zero_unresolved": True}
    assert meta["missing_textures"] == []
    assert meta["assets_complete"] is True
    assert meta["runtime_ready"] is False


def test_repair_object_fetches_via_http_and_promotes_runtime_ready_when_validated(tmp_path):
    obj_dir = _make_sample_object(tmp_path)
    seen_urls: list[str] = []

    def fake_get(url: str) -> bytes:
        seen_urls.append(url)
        return b"FAKE_PNG_BYTES:" + url.encode("utf-8")

    res = repair.repair_object(
        obj_dir,
        endpoint="https://hf-mirror.example",
        mark_runtime_ready=True,
        runtime_validated=True,
        inspect_fn=lambda p: repair.inspect_usd_file(p, use_pxr=False),
        http_get_fn=fake_get,
    )
    assert res["zero_unresolved"] is True
    assert res["assets_complete"] is True
    assert res["runtime_ready"] is True
    assert len(seen_urls) == 2
    assert all(
        u.startswith(
            "https://hf-mirror.example/datasets/nvidia/USDCraft-Daily-10K/resolve/"
            "e0ea60db29f6b41b7a89e2e029eadaefdc95aae9/"
            "deformable/F01_apparel_wearables/V1354_abaya/02_sample/physx/textures/"
        )
        for u in seen_urls
    )
    meta = json.loads((obj_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["runtime_ready"] is True
    assert meta["source"]["runtime_validated"] is True


def test_repair_object_never_promotes_runtime_ready_if_texture_missing(tmp_path):
    obj_dir = _make_sample_object(tmp_path)

    def failing_get(url: str) -> bytes:
        raise OSError("network offline")

    res = repair.repair_object(
        obj_dir,
        mark_runtime_ready=True,
        runtime_validated=True,
        inspect_fn=lambda p: repair.inspect_usd_file(p, use_pxr=False),
        http_get_fn=failing_get,
    )
    assert res["zero_unresolved"] is False
    assert len(res["failed_fetches"]) == 2
    assert res["assets_complete"] is False
    assert res["runtime_ready"] is False
    meta = json.loads((obj_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["runtime_ready"] is False
    assert meta["missing_textures"] == ["textures/fabric_color.png", "textures/fabric_roughness.png"]


def test_repair_batch_uses_audit_hint_for_binary_usdc_without_pxr(tmp_path):
    oid = "Deformable/usdcraft_daily_plush_camel/00002"
    obj_dir = tmp_path / "Object" / "RoboDojo" / oid
    obj_dir.mkdir(parents=True)
    (obj_dir / "object.usdc").write_bytes(b"PXR-USDC-DUMMY-BINARY")
    (obj_dir / "metadata.json").write_text(
        json.dumps(
            {
                "source": {
                    "dataset": "nvidia/USDCraft-Daily-10K",
                    "revision": "rev1",
                    "object": "deformable/F04_soft_filled/V1738_plush_camel/03_camel",
                },
                "runtime_ready": False,
            }
        ),
        encoding="utf-8",
    )
    audit_path = tmp_path / "deformable_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "objects": [
                    {
                        "id": oid,
                        "size_m": [0.31, 0.14, 0.22],
                        "bbox_min_m": [-0.155, -0.07, 0.0],
                        "bbox_max_m": [0.155, 0.07, 0.22],
                        "texture_refs": ["textures/camel_color.png"],
                        "missing_textures": ["textures/camel_color.png"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = repair.repair_batch(
        tmp_path,
        audit_json=audit_path,
        workers=1,
        inspect_fn=lambda p: repair.inspect_usd_file(p, use_pxr=False),
        http_get_fn=lambda _url: b"PNG_CAMEL",
    )
    assert report["summary"]["total"] == 1
    assert report["summary"]["zero_unresolved"] == 1
    assert report["summary"]["valid_size"] == 1
    assert report["summary"]["assets_complete"] == 1
    assert (obj_dir / "textures" / "camel_color.png").read_bytes() == b"PNG_CAMEL"
    meta = json.loads((obj_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["physics"]["size"] == [0.31, 0.14, 0.22]
    assert meta["assets_complete"] is True
    assert meta["runtime_ready"] is False


def test_repair_object_dry_run_makes_no_filesystem_writes(tmp_path):
    obj_dir = _make_sample_object(tmp_path)
    before_meta = (obj_dir / "metadata.json").read_text(encoding="utf-8")
    res = repair.repair_object(
        obj_dir,
        dry_run=True,
        inspect_fn=lambda p: repair.inspect_usd_file(p, use_pxr=False),
    )
    assert res["dry_run"] is True
    assert res["fetched_count"] == 2
    assert not (obj_dir / "textures").exists()
    assert (obj_dir / "metadata.json").read_text(encoding="utf-8") == before_meta


def test_repair_batch_patch_tree_resumes_and_uses_audit_hint(tmp_path):
    oid = "Deformable/usdcraft_daily_abaya/00001"
    obj_dir = tmp_path / "Object" / "RoboDojo" / oid
    obj_dir.mkdir(parents=True)
    # Patch tree without object.usdc: relies on audit_hint + existing metadata.json
    (obj_dir / "metadata.json").write_text(json.dumps({"uuid": "u1", "runtime_ready": False}), encoding="utf-8")
    audit_path = tmp_path / "deformable_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "objects": [
                    {
                        "id": oid,
                        "hf_dataset": "nvidia/USDCraft-Daily-10K",
                        "hf_revision": "rev1",
                        "hf_path": "deformable/F01/V1354_abaya/02_sample",
                        "hf_object_id": "ds3_V1354_02",
                        "size_m": [1.54, 1.448, 0.0108],
                        "bbox_min_m": [-0.77, 0.0, 0.0],
                        "bbox_max_m": [0.77, 1.448, 0.0108],
                        "texture_refs": ["textures/a.png", "textures/b.png"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    calls: list[str] = []

    def fake_get(url: str) -> bytes:
        calls.append(url)
        return b"PNGDATA:" + url.encode()

    # First run fetches both textures
    rep1 = repair.repair_batch(
        tmp_path,
        audit_json=audit_path,
        use_audit_hint=True,
        workers=2,
        progress_every=1,
        http_get_fn=fake_get,
    )
    assert rep1["summary"]["textures_fetched"] == 2
    assert rep1["summary"]["zero_unresolved"] == 1
    assert rep1["summary"]["bytes_fetched"] > 0
    assert len(calls) == 2

    # Second run (resume) sees both non-empty files already on disk and fetches 0
    rep2 = repair.repair_batch(
        tmp_path,
        audit_json=audit_path,
        use_audit_hint=True,
        workers=2,
        http_get_fn=fake_get,
    )
    assert rep2["summary"]["textures_fetched"] == 0
    assert rep2["summary"]["zero_unresolved"] == 1
    assert len(calls) == 2


def test_http_get_retries_on_truncated_or_html_payload(monkeypatch):
    class FakeResp:
        def __init__(self, body: bytes, cl: str | None = None):
            self._body = body
            self.headers = {"Content-Length": cl} if cl is not None else {}

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    seq = [
        FakeResp(b"<!DOCTYPE html><html>502 Bad Gateway</html>"),
        FakeResp(b"abc", cl="10"),
        FakeResp(b"GOOD_BYTES", cl="10"),
    ]
    monkeypatch.setattr(repair.urllib.request, "urlopen", lambda _req, timeout=90.0: seq.pop(0))
    got = repair.http_get("https://example.test/tex.png", attempts=4, sleep_fn=lambda _s: None)
    assert got == b"GOOD_BYTES"
