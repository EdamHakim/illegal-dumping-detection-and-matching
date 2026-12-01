"""Hand check of the test complaints: an HTML page to look at and a CSV to edit, then the edits back into the rows."""
import html
import json
import os
from pathlib import Path

import pandas as pd

from complaints.check import is_arabic_script

COLUMNS = ["clip_id", "kind", "lang", "attrs", "text", "ok"]
YES = {"y", "yes", "1"}


def build_review(rows, frames_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test = [r for r in rows if r["split"] == "test"]
    df = pd.DataFrame([{"clip_id": r["clip_id"], "kind": r["kind"], "lang": r["lang"],
                        "attrs": json.dumps(r["attrs"], ensure_ascii=False), "text": r["text"], "ok": ""} for r in test],
                      columns=COLUMNS).sort_values(["clip_id", "kind", "lang"], kind="stable")
    csv = out_dir / "review.csv"
    df.to_csv(csv, index=False, encoding="utf-8-sig")  # BOM so Excel opens the Arabic correctly

    parts = ["<!doctype html><meta charset='utf-8'><title>O2 complaint review</title>",
             "<style>body{font:15px system-ui;margin:24px;max-width:1300px}img{width:100%}"
             "section{border-top:2px solid #ccc;padding:12px 0}td{padding:4px 8px;vertical-align:top}"
             ".k{color:#666;white-space:nowrap}</style>",
             "<h1>O2 test complaints</h1><p>Edit wording in review.csv; set ok to y, or redraft when a fact is wrong. "
             "Save as <b>CSV UTF-8</b>.</p>"]
    # near-misses are wrong on purpose; say which detail so the reviewer does not flag it
    wrong = {(r["clip_id"], r["kind"]): f" (wrong on purpose: {json.dumps(r['old'], ensure_ascii=False)} → {json.dumps(r['new'], ensure_ascii=False)})"
             for r in test if r["kind"] != "true"}
    for clip, g in df.groupby("clip_id", sort=True):
        src = os.path.relpath(Path(frames_dir) / f"{clip}.jpg", out_dir).replace(os.sep, "/")
        parts.append(f"<section><h2>{clip}</h2><img src='{html.escape(src)}' alt='contact sheet {clip}'>"
                     f"<p class='k'>{html.escape(g["attrs"].iloc[0])}</p><table>")
        for r in g.itertuples():
            note = wrong.get((clip, r.kind), "")
            parts.append(f"<tr><td class='k'>{r.kind} · {r.lang}{html.escape(note)}</td><td dir='auto'>{html.escape(r.text)}</td></tr>")
        parts.append("</table></section>")
    page = out_dir / "review.html"
    page.write_text("\n".join(parts), encoding="utf-8")
    return page, csv


def apply_review(rows, csv):
    """Returns (rows with approved edits applied and checked=True, clip ids marked for redraft)."""
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    index = {(r["clip_id"], r["kind"], r["lang"]): i for i, r in enumerate(rows) if r["split"] == "test"}
    for r in df.itertuples():
        if (r.clip_id, r.kind, r.lang) not in index:
            raise ValueError(f"{r.clip_id}: review row {r.kind}/{r.lang} matches no complaint")
        if r.lang == "aeb" and not is_arabic_script(r.text):
            raise ValueError(f"{r.clip_id}: {r.kind}/aeb text is not Arabic script (was the CSV saved as plain CSV, not CSV UTF-8?)")
    ok = df.ok.str.strip().str.lower()
    redraft = sorted(set(df.clip_id[ok == "redraft"]))
    out = [dict(r) for r in rows]
    for r, flag in zip(df.itertuples(), ok):
        if flag in YES and r.clip_id not in redraft:
            row = out[index[(r.clip_id, r.kind, r.lang)]]
            row["text"], row["checked"] = r.text, True
    return out, redraft
