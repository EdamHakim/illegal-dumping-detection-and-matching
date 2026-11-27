import copy

import pandas as pd
import pytest

from complaints.check import merge, read_jsonl, validate, write_jsonl

LABELS = pd.DataFrame([
    {"clip_id": "vid0001", "split": "train", "label": True, "time_of_day": "day", "event_type": "static dumping"},
    {"clip_id": "vid0002", "split": "test", "label": True, "time_of_day": "night", "event_type": "dynamic dumping"},
])
TEXT = {"en": "I saw a man leave bags by the bins this afternoon.",
        "fr": "J'ai vu un homme laisser des sacs près des poubelles cet après-midi.",
        "aeb": "شفت راجل حط شكاير حذا البوبالات العشية."}


def make_rows(clip="vid0001", split="train"):
    tod = "day" if clip == "vid0001" else "night"
    motion = "static" if clip == "vid0001" else "dynamic"
    attrs = {"vehicle": "van", "vehicle_colour": "white", "people": 1, "on_foot": False, "waste": "bags",
             "motion": motion, "scene": "bins next to a wall", "time_of_day": tod}
    en = []
    for p in range(1, (4 if split == "train" else 1) + 1):
        en.append({"kind": "true", "phrasing": p, "attrs": attrs, "changed_field": None, "old": None, "new": None})
    en.append({"kind": "near_miss_1", "phrasing": None, "attrs": dict(attrs, waste="furniture"), "changed_field": "waste",
               "old": {"waste": "bags"}, "new": {"waste": "furniture"}})
    en.append({"kind": "near_miss_2", "phrasing": None, "attrs": dict(attrs, vehicle_colour="red"),
               "changed_field": "vehicle_colour", "old": {"vehicle_colour": "white"}, "new": {"vehicle_colour": "red"}})
    rows = []
    for lang in ("en", "fr", "aeb"):
        for r in en:
            rows.append(dict(copy.deepcopy(r), clip_id=clip, split=split, lang=lang, text=TEXT[lang], checked=False))
    return rows


def find(rows, kind, lang="en", phrasing=None):
    return [r for r in rows if r["kind"] == kind and r["lang"] == lang and (phrasing is None or r["phrasing"] == phrasing)]


def set_nm(rows, kind, attrs_update, field, old, new):
    for r in rows:
        if r["kind"] == kind:
            r["attrs"].update(attrs_update)
            r["changed_field"], r["old"], r["new"] = field, old, new


def errs(rows):
    return validate(rows, LABELS)


def test_valid_set_passes():
    assert errs(make_rows() + make_rows("vid0002", "test")) == []


def test_count_per_split():
    rows = [r for r in make_rows() if not (r["kind"] == "true" and r["phrasing"] == 4)]
    e = errs(rows)
    assert e and all("vid0001" in m for m in e)


def test_unknown_clip_rejected():
    assert errs(make_rows("vid0009", "train"))


def test_near_miss_changes_one_field():
    rows = make_rows()
    for r in rows:
        if r["kind"] == "near_miss_1":
            r["attrs"]["people"] = 3  # a second change that old/new do not record
    assert any("vid0001" in m for m in errs(rows))


def test_near_miss_old_must_match_true():
    rows = make_rows()
    set_nm(rows, "near_miss_1", {"waste": "furniture"}, "waste", {"waste": "rubble"}, {"waste": "furniture"})
    assert errs(rows)


def test_near_misses_change_different_fields():
    rows = make_rows()
    set_nm(rows, "near_miss_2", {"vehicle_colour": "white", "waste": "tyres"}, "waste", {"waste": "bags"}, {"waste": "tyres"})
    assert errs(rows)


def test_near_miss_on_unknown_field_rejected():
    rows = make_rows()
    for r in rows:
        r["attrs"]["vehicle_colour"] = "unknown"
    set_nm(rows, "near_miss_2", {"vehicle_colour": "red"}, "vehicle_colour",
           {"vehicle_colour": "unknown"}, {"vehicle_colour": "red"})
    assert errs(rows)


def test_vehicle_move_sets_linked_fields():
    rows = make_rows()
    for r in rows:  # true complaint: on foot, no vehicle
        r["attrs"].update(vehicle="none", vehicle_colour=None, on_foot=True)
    set_nm(rows, "near_miss_2", {"vehicle": "truck", "vehicle_colour": "white", "on_foot": False}, "vehicle",
           {"vehicle": "none", "vehicle_colour": None, "on_foot": True},
           {"vehicle": "truck", "vehicle_colour": "white", "on_foot": False})
    assert errs(rows) == []
    rows2 = copy.deepcopy(rows)
    for r in rows2:
        if r["kind"] == "near_miss_2":
            r["attrs"].update(vehicle_colour=None, on_foot=True)
            r["old"], r["new"] = {"vehicle": "none"}, {"vehicle": "truck"}
    assert errs(rows2)


def test_on_foot_alone_rejected():
    rows = make_rows()
    set_nm(rows, "near_miss_2", {"vehicle_colour": "white", "on_foot": True}, "on_foot", {"on_foot": False}, {"on_foot": True})
    assert errs(rows)


@pytest.mark.parametrize("upd", [{"vehicle": "none", "vehicle_colour": "red", "on_foot": True},
                                 {"vehicle_colour": None}, {"on_foot": True}])
def test_attr_consistency(upd):
    rows = make_rows()
    for r in rows:
        r["attrs"].update(upd)
    assert errs(rows)


def test_unknown_people_allowed():
    rows = make_rows()
    for r in rows:
        r["attrs"]["people"] = "unknown"
    assert errs(rows) == []
    for r in rows:
        r["attrs"]["people"] = 0
    assert errs(rows)


def test_unknown_waste_allowed():
    rows = make_rows()
    for r in rows:
        r["attrs"]["waste"] = "unknown"
    set_nm(rows, "near_miss_1", {"waste": "unknown", "people": 2}, "people", {"people": 1}, {"people": 2})
    assert errs(rows) == []


def test_phrasings_share_attrs():
    rows = make_rows()
    r = find(rows, "true", "en", 2)[0]
    r["attrs"] = dict(r["attrs"], people=2)
    assert errs(rows)


def test_time_of_day_and_motion_match_metadata():
    rows = make_rows()
    for r in rows:
        r["attrs"]["motion"] = "dynamic"
    assert errs(rows)
    rows = make_rows()
    for r in rows:
        r["attrs"]["time_of_day"] = "night"
    assert errs(rows)


@pytest.mark.parametrize("lang,text", [("en", "Clip vid0123 shows it."), ("en", "He left it at 4 seconds."),
                                       ("en", "Seen at 00:04."), ("en", "It was around 11:30."),
                                       ("en", "A static dumping by the wall."), ("fr", "Il l'a jeté en 4 secondes."),
                                       ("fr", "C'était vers 23h30."), ("aeb", "رماها في ٤ ثواني")])
def test_leak_detected(lang, text):
    rows = make_rows()
    find(rows, "true", lang, 1)[0]["text"] = text
    assert errs(rows)


@pytest.mark.parametrize("text", ["I saw 2 men leave bags.", "It was around 11 last night.", "Three bags, maybe 4."])
def test_leak_regex_ignores_counts(text):
    rows = make_rows()
    find(rows, "true", "en", 1)[0]["text"] = text
    assert errs(rows) == []


def test_aeb_must_be_arabic_script():
    rows = make_rows()
    find(rows, "true", "aeb", 1)[0]["text"] = "ra9el hbat 3and el poubelle"
    assert errs(rows)


def test_translations_match_english_keys():
    rows = [r for r in make_rows() if not (r["lang"] == "fr" and r["kind"] == "near_miss_1")]
    assert errs(rows)


def test_translations_copy_fields():
    rows = make_rows()
    r = find(rows, "near_miss_1", "fr")[0]
    r["new"] = {"waste": "tyres"}
    r["attrs"]["waste"] = "tyres"
    assert errs(rows)


def test_merge_duplicate_raises(tmp_path):
    rows = make_rows()
    write_jsonl(rows, tmp_path / "en_01.jsonl")
    write_jsonl(rows[:1], tmp_path / "en_02.jsonl")
    with pytest.raises(ValueError):
        merge(tmp_path)


def test_merge_fix_overrides_batch(tmp_path):
    a, b = make_rows(), make_rows("vid0002", "test")
    write_jsonl(a + b, tmp_path / "en_01.jsonl")
    fixed = [dict(r, text="I saw a man leave some bags near the bins.") for r in a if r["lang"] == "en"]
    write_jsonl(fixed, tmp_path / "fix_01.jsonl")
    out = merge(tmp_path)
    assert len(out) == len(a) + len(b)
    en1 = [r for r in out if r["clip_id"] == "vid0001" and r["lang"] == "en"]
    assert {r["text"] for r in en1} == {"I saw a man leave some bags near the bins."}
    assert [r for r in out if r["clip_id"] == "vid0002"] == b
    assert errs(out) == []


def test_jsonl_roundtrip_keeps_arabic(tmp_path):
    rows = make_rows()
    write_jsonl(rows, tmp_path / "x.jsonl")
    assert read_jsonl(tmp_path / "x.jsonl") == rows
