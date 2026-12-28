"""Unit tests for scripts/objects/fix_captions_audit.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fix_captions_audit as F  # noqa: E402


def _entry(cat_en, cat_zh, en, zh):
    return {"category": {"en": cat_en, "zh": cat_zh}, "en": en, "zh": zh}


def test_diff_tables_and_bucket_classification():
    before = {
        "Articulation/robocasa_oven/00000": _entry(
            "appliance",
            "电器",
            ["wall oven", "brown wall oven", "60 cm wide brown wall oven"],
            ["嵌入式烤箱", "棕色嵌入式烤箱", "60厘米宽棕色嵌入式烤箱"],
        ),
        "Rigid/robocasa_saucepan/00002": _entry(
            "pot",
            "锅",
            ["saucepan", "brown saucepan", "23 by 8 cm brown saucepan"],
            ["奶锅", "棕色奶锅", "宽23高8厘米棕色奶锅"],
        ),
        "Rigid/projectsim_apple/00000": _entry(
            "fruit",
            "水果",
            ["apple", "articulated apple", "detailed articulated apple prop"],
            ["苹果", "可动苹果", "精细可动关节结构苹果"],
        ),
        "Rigid/usdcraft_network_switch/00003": _entry(
            "supply",
            "用品",
            ["network switch", "orange network switch", "48 by 34 by 4.4 cm orange network switch"],
            ["网络交换机", "橙色网络交换机", "48×34×4.4厘米橙色网络交换机"],
        ),
    }
    after = {
        **before,
        "Articulation/robocasa_oven/00000": _entry(
            "appliance",
            "电器",
            ["wall oven", "grey wall oven", "60 cm wide grey wall oven"],
            ["嵌入式烤箱", "灰色嵌入式烤箱", "60厘米宽灰色嵌入式烤箱"],
        ),
        "Rigid/robocasa_saucepan/00002": _entry(
            "lid",
            "盖子",
            ["saucepan lid", "grey saucepan lid", "23 by 8 cm grey saucepan lid"],
            ["奶锅盖", "灰色奶锅盖", "宽23高8厘米灰色奶锅盖"],
        ),
        "Rigid/projectsim_apple/00000": _entry(
            "fruit",
            "水果",
            ["apple", "fresh apple", "rigid fresh apple prop"],
            ["苹果", "仿真苹果", "仿真刚体苹果模型"],
        ),
        "Rigid/usdcraft_network_switch/00003": _entry(
            "supply",
            "用品",
            ["network switch", "grey network switch", "48 by 34 by 4.4 cm grey network switch"],
            ["网络交换机", "灰色网络交换机", "48×34×4.4厘米灰色网络交换机"],
        ),
        "Articulation/brochure/00000": _entry(
            "paper",
            "纸品",
            ["brochure", "A5 brochure", "navy blue A5 brochure with an orange band"],
            ["宣传册", "A5宣传册", "封面带橙色条纹的藏青色A5宣传册"],
        ),
    }
    changes = F.diff_tables(before, after)
    by_oid = {c["oid"]: c for c in changes}
    assert set(by_oid) == set(after)
    assert by_oid["Articulation/robocasa_oven/00000"]["bucket"] == "robocasa_articulation"
    assert by_oid["Rigid/robocasa_saucepan/00002"]["bucket"] == "robocasa_rigid_lid"
    assert by_oid["Rigid/projectsim_apple/00000"]["bucket"] == "projectsim_rigid"
    assert by_oid["Rigid/usdcraft_network_switch/00003"]["bucket"] == "usdcraft_network_switch"
    assert by_oid["Articulation/brochure/00000"]["bucket"] == "xuheming_added"
    assert by_oid["Articulation/brochure/00000"]["action"] == "added"


def test_build_patched_description_preserves_fields_and_fixes_lid_prose():
    lid_prose = "A RoboCasa kitchen object, saucepan (objects_lightwheel/saucepan/Saucepan003/Saucepan003_Lid)."
    base = {
        "uuid": "u-lid",
        "caption": {"name": ["Saucepan003_Lid"]},
        "description": [lid_prose],
        "names": _entry(
            "pot",
            "锅",
            ["saucepan", "brown saucepan", "23 by 8 cm brown saucepan"],
            ["奶锅", "棕色奶锅", "宽23高8厘米棕色奶锅"],
        ),
    }
    new_names = _entry(
        "lid",
        "盖子",
        ["saucepan lid", "grey saucepan lid", "23 by 8 cm grey saucepan lid"],
        ["奶锅盖", "灰色奶锅盖", "宽23高8厘米灰色奶锅盖"],
    )
    patched = F.build_patched_description("Rigid/robocasa_saucepan/00002", new_names, base_desc=base)
    assert patched["uuid"] == "u-lid"
    assert patched["caption"] == {"name": ["Saucepan003_Lid"]}
    assert patched["description"] == [
        "A RoboCasa kitchen object, saucepan lid (objects_lightwheel/saucepan/Saucepan003/Saucepan003_Lid)."
    ]
    assert patched["names"] == new_names


def test_generate_audit_bundle_stages_only_changed_and_writes_reports(tmp_path):
    before = {
        "Rigid/robocasa_saucepan/00002": _entry(
            "pot",
            "锅",
            ["saucepan", "brown saucepan", "23 by 8 cm brown saucepan"],
            ["奶锅", "棕色奶锅", "宽23高8厘米棕色奶锅"],
        ),
    }
    brochure_names = _entry(
        "paper",
        "纸品",
        ["brochure", "A5 brochure", "navy blue A5 brochure with an orange band"],
        ["宣传册", "A5宣传册", "封面带橙色条纹的藏青色A5宣传册"],
    )
    after = {
        "Rigid/robocasa_saucepan/00002": _entry(
            "lid",
            "盖子",
            ["saucepan lid", "grey saucepan lid", "23 by 8 cm grey saucepan lid"],
            ["奶锅盖", "灰色奶锅盖", "宽23高8厘米灰色奶锅盖"],
        ),
        "Articulation/brochure/00000": brochure_names,
    }
    lid_prose = "A RoboCasa kitchen object, saucepan (objects_lightwheel/saucepan/Saucepan003/Saucepan003_Lid)."
    descriptions_map = {
        "Rigid/robocasa_saucepan/00002": {
            "namespace": "RoboDojo",
            "description": {
                "uuid": "u1",
                "description": [lid_prose],
                "names": before["Rigid/robocasa_saucepan/00002"],
            },
        },
        "Articulation/brochure/00000": {
            "namespace": "xuheming",
            "description": {"uuid": "u2", "names": brochure_names},
        },
    }
    out = tmp_path / "audit_out"
    summary = F.generate_audit_bundle(before, after, out, descriptions_map=descriptions_map)
    assert summary["total_changes"] == 2
    assert summary["staged_files"] == 1
    assert summary["skipped_already_matching"] == 1
    assert summary["skipped_oids"] == ["Articulation/brochure/00000"]

    staged_lid = out / "submit_staging/Assets/Object/RoboDojo/Rigid/robocasa_saucepan/00002/description.json"
    assert staged_lid.is_file()
    assert json.loads(staged_lid.read_text(encoding="utf-8"))["names"] == after["Rigid/robocasa_saucepan/00002"]
    assert not (out / "submit_staging/Assets/Object/xuheming/Articulation/brochure/00000/description.json").exists()
    assert (out / "summary.json").is_file()
    assert (out / "changes.jsonl").is_file()
    assert "Rigid/robocasa_saucepan/00002" in (out / "report.md").read_text(encoding="utf-8")


def test_generate_audit_bundle_rejects_invalid_table(tmp_path):
    bad_after = {
        "Rigid/x/00000": _entry("cup", "杯子", ["cup", "big cup", "very big cup"], ["杯子", "大杯", "超大杯"]),
    }
    with pytest.raises(ValueError, match="problem"):
        F.generate_audit_bundle({}, bad_after, tmp_path / "bad")
