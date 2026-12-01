import pandas as pd
import pytest

from complaints.review import apply_review, build_review
from test_check import make_rows


def full_set():
    rows = make_rows("vid0001", "train")
    for i in range(50):
        rows += [dict(r, clip_id=f"vid{i + 100:04d}") for r in make_rows("vid0002", "test")]
    return rows


def write_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def test_review_lists_only_test_clips(tmp_path):
    rows = full_set()
    html, csv = build_review(rows, tmp_path / "frames", tmp_path / "out")
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    assert len(df) == 450 and df.clip_id.nunique() == 50 and "vid0001" not in set(df.clip_id)
    assert list(df.columns) == ["clip_id", "kind", "lang", "attrs", "text", "ok"]
    assert (df.ok == "").all()
    page = html.read_text(encoding="utf-8")
    assert "vid0100.jpg" in page and "vid0001" not in page
    assert page.count("wrong on purpose") == page.count("near_miss_")


def test_apply_sets_checked_and_text(tmp_path):
    rows = full_set()
    _, csv = build_review(rows, tmp_path / "frames", tmp_path / "out")
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    m = (df.clip_id == "vid0100") & (df.kind == "true") & (df.lang == "en")
    df.loc[m, "text"] = "Edited wording."
    df.loc[df.clip_id == "vid0100", "ok"] = "y"
    write_csv(df, csv)
    out, redraft = apply_review(rows, csv)
    hit = [r for r in out if r["clip_id"] == "vid0100"]
    assert redraft == [] and all(r["checked"] for r in hit) and len(hit) == 9
    assert [r["text"] for r in hit if r["kind"] == "true" and r["lang"] == "en"] == ["Edited wording."]


def test_unchecked_rows_untouched(tmp_path):
    rows = full_set()
    _, csv = build_review(rows, tmp_path / "frames", tmp_path / "out")
    out, _ = apply_review(rows, csv)
    assert out == rows


def test_apply_unknown_row_raises(tmp_path):
    rows = full_set()
    _, csv = build_review(rows, tmp_path / "frames", tmp_path / "out")
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.loc[0, "clip_id"] = "vid9999"
    write_csv(df, csv)
    with pytest.raises(ValueError, match="vid9999"):
        apply_review(rows, csv)


def test_apply_redraft_returns_clip(tmp_path):
    rows = full_set()
    _, csv = build_review(rows, tmp_path / "frames", tmp_path / "out")
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.loc[df.clip_id == "vid0101", "ok"] = "y"
    df.loc[(df.clip_id == "vid0101") & (df.kind == "near_miss_1") & (df.lang == "en"), "ok"] = "redraft"
    df.loc[(df.clip_id == "vid0101") & (df.kind == "true") & (df.lang == "en"), "text"] = "Changed."
    write_csv(df, csv)
    out, redraft = apply_review(rows, csv)
    assert redraft == ["vid0101"]
    assert [r for r in out if r["clip_id"] == "vid0101"] == [r for r in rows if r["clip_id"] == "vid0101"]


def test_apply_rejects_mangled_arabic(tmp_path):
    rows = full_set()
    _, csv = build_review(rows, tmp_path / "frames", tmp_path / "out")
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.loc[df.lang == "aeb", "text"] = "???? ??? ?????"
    df["ok"] = "y"
    write_csv(df, csv)
    with pytest.raises(ValueError, match="Arabic"):
        apply_review(rows, csv)
