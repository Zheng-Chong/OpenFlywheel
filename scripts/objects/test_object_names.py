import json
import re
import sys
import types

import object_names


def test_table_follows_the_conventions():
    assert object_names.problems(object_names.load()) == []


def entry(en, zh, category=("cup", "杯子")):
    return {"category": {"en": category[0], "zh": category[1]}, "en": en, "zh": zh}


def test_problems_catch_levels_order_articles_and_shared_detail():
    good = ["plastic cup", "clear plastic cup", "small clear plastic cup with a lid"]
    zh = ["塑料杯", "透明塑料杯", "带盖的小号透明塑料杯"]
    assert object_names.problems({"a": entry(good, zh)}) == []
    found = object_names.problems(
        {
            "short": entry(good[:2], zh),
            "order": entry([good[1], good[0], good[2]], zh),
            "article": entry(["the cup", *good[1:]], zh),
            "place": entry(good, [*zh[:2], "左边的小号透明塑料杯"]),
            "category": entry(good, zh, ("plastic cup", "杯子")),
            "wordy": entry(good, zh, ("small plastic drinking cup", "杯子")),
            "nocat": {"en": good, "zh": zh},
        }
    )
    assert [p.split(":")[0] for p in found[:6]] == [
        "short en",
        "order en",
        "article en",
        "place zh",
        "category en",
        "wordy en",
    ]
    assert "nocat: keys ['en', 'zh'], want category, en, zh" in found
    shared = "en 'small clear plastic cup with a lid' is the most detailed name of ['order', 'article', 'place', "
    assert any(p.startswith(shared) for p in found)


def test_apply_writes_names_and_keeps_the_rest(tmp_path):
    d = tmp_path / "Rigid/cup/00000"
    d.mkdir(parents=True)
    (d / "description.json").write_text(json.dumps({"uuid": "u", "caption": {}, "description": ["a cup"]}))
    names = entry(["plastic cup"], ["塑料杯"])
    table = {"Rigid/cup/00000": names, "Rigid/cup/00001": names}
    assert object_names.apply(tmp_path, table) == ["Rigid/cup/00000"]
    data = json.loads((d / "description.json").read_text(encoding="utf-8"))
    assert data == {"uuid": "u", "caption": {}, "description": ["a cup"], "names": names}
    assert object_names.apply(tmp_path, table) == []  # unchanged files are left alone


def test_apply_creates_description_and_missing_lists_gaps(tmp_path):
    for oid in ("Rigid/cup/00000", "Rigid/cup/00001", "Geometry/photo/00000"):
        (tmp_path / oid).mkdir(parents=True)
    (tmp_path / "Geometry/photo/map.json").write_text("{}")
    names = entry(["plastic cup"], ["塑料杯"])
    assert object_names.missing(tmp_path, {"Rigid/cup/00000": names}) == ["Geometry/photo/00000", "Rigid/cup/00001"]
    assert object_names.apply(tmp_path, {"Rigid/cup/00001": names}) == ["Rigid/cup/00001"]
    assert json.loads((tmp_path / "Rigid/cup/00001/description.json").read_text(encoding="utf-8")) == {"names": names}


def test_templates_take_names_in_their_language(monkeypatch):
    seeding = types.ModuleType("env.seeding")
    seeding.seed_everywhere = lambda seed: None
    monkeypatch.setitem(sys.modules, "env.seeding", seeding)  # the real one imports torch and warp
    from env.description_manager.desc_manager import DescManager

    table = object_names.load()
    objects = {"src": table["Rigid/measuring_cup/00001"], "dst": table["Rigid/measuring_cup/00000"]}

    class Layout:  # what layout_manager.get_label_descriptions returns: the category, then the names
        def get_label_descriptions(self, env_idx, label=None, inst_name=None, lang=None):
            return [objects[label]["category"][lang], *objects[label][lang]]

    templates = {"en": "Pour the beans from the <src> into the <dst>.", "zh": "把<src>里的豆子倒进<dst>。"}
    for lang, template in templates.items():
        env = types.SimpleNamespace(
            scene_manager=types.SimpleNamespace(layout_manager=Layout()),
            gen_instruction=lambda env_idx, t=template: [t],
        )
        manager = DescManager(1, {"train": 30}, "train")
        manager.initialize(env)
        said = manager.instruction[0]
        assert said and all("<" not in s for s in said)
        pattern = re.escape(template).replace(re.escape("<src>"), "(.+)").replace(re.escape("<dst>"), "(.+)")
        for s in said:
            src, dst = re.fullmatch(pattern, s).groups()
            # the shared "cup" and "measuring cup" never name either cup
            assert src in objects["src"][lang][1:] and dst in objects["dst"][lang][1:], s


def test_aliases_share_names(tmp_path):
    path = tmp_path / "names.json"
    raw = {"Clutter/b/00000": entry(["b"], ["瓶"]), "Articulation/b/00000": "Clutter/b/00000"}
    path.write_text(json.dumps(raw))
    table = object_names.load(path)
    assert table["Articulation/b/00000"] == table["Clutter/b/00000"]


def test_audit_regressions_fixed_in_object_names():
    table = object_names.load()

    # 1. Rigid/projectsim_* (269) and ALL Rigid/* entries must never be labeled articulated / 可动 / 关节.
    ps_rigid = {k: v for k, v in table.items() if k.startswith("Rigid/projectsim_")}
    assert len(ps_rigid) == 269
    en_art_re = re.compile(r"(?<!non-)(?<!non )(?<!not )\barticulated\b", re.IGNORECASE)
    zh_art_re = re.compile(r"(?<!不)可动|(?<!无)关节")
    for oid, ent in table.items():
        if not oid.startswith("Rigid/"):
            continue
        assert not en_art_re.search(" ".join(ent["en"])), oid
        assert not zh_art_re.search(" ".join(ent["zh"])), oid

    # 1b. Former 13 Rigid/gso_* "可动人偶" entries use static rigid "人偶模型" while keeping English "action figure".
    assert table["Rigid/gso_action_figure/00000"]["zh"][0] == "人偶模型"
    assert table["Rigid/gso_action_figure/00000"]["en"][0] == "action figure"
    assert "人偶模型" in table["Rigid/gso_toy/00094"]["zh"][2]
    assert "人偶模型" in table["Rigid/gso_toy/00095"]["zh"][2]

    # 2. Specific mislabels fixed.
    lid = table["Rigid/robocasa_saucepan/00002"]
    assert lid["category"] == {"en": "lid", "zh": "盖子"}
    assert lid["en"][0] == "saucepan lid" and lid["en"][1] == "grey saucepan lid"

    sw = table["Rigid/usdcraft_network_switch/00003"]
    assert sw["en"][1] == "grey network switch" and sw["zh"][1] == "灰色网络交换机"

    # 2b. P3-3A visual blindspot caption fixes (P2-4/P2-5 discoveries).
    bowl = table["Rigid/rfw_soup_bowl/00000"]
    assert bowl["category"] == {"en": "bowl", "zh": "碗"}
    assert bowl["en"][0] == "soup bowl" and "porcelain" in bowl["en"][2] and "red" not in " ".join(bowl["en"])
    assert bowl["zh"][1] == "青花瓷汤碗" and "红" not in "".join(bowl["zh"])

    cushion = table["Geometry/cube_cushion/00002"]
    assert cushion["en"][1] == "light grey rhombus pad" and "blue" not in " ".join(cushion["en"])
    assert cushion["zh"][1] == "浅灰色斜方垫片" and "蓝" not in "".join(cushion["zh"])

    # 3. All 13 xuheming objects are present in object_names.json.
    for oid in (
        "Articulation/brochure/00000",
        "Rigid/candy/00000",
        "Rigid/candy/00001",
        "Rigid/candy/00002",
        "Rigid/e14_lamp_socket/00000",
        "Rigid/e14_led_bulb/00000",
        "Rigid/e27_lamp_socket/00000",
        "Rigid/e27_led_bulb/00000",
        "Rigid/popcorn/00000",
        "Rigid/popcorn/00001",
        "Rigid/popcorn/00002",
        "Rigid/popcorn_bucket/00000",
        "Rigid/popcorn_scoop/00000",
    ):
        assert oid in table, f"missing xuheming entry {oid}"
