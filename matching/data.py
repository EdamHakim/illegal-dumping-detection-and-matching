"""Act windows around an onset, step pooling, complaint keys and QVHighlights (moment, query) pairs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from detection.sampling import STEP


def act_window(feats, onset, step=STEP, before=2.0, after=8.0):
    t = np.arange(len(feats)) * step
    w = feats[(t >= onset - before) & (t < onset + after)]
    return w if len(w) else feats[-1:]


def pool_steps(x, factor=4):
    return np.stack([x[i:i + factor].mean(0) for i in range(0, len(x), factor)])


def text_key(clip_id, kind, phrasing, lang):
    return f"{clip_id}|{kind}|{int(phrasing) if phrasing == phrasing else 0}|{lang}"


def load_complaints(path):
    df = pd.read_json(path, lines=True)
    df["key"] = [text_key(r.clip_id, r.kind, r.phrasing, r.lang) for r in df.itertuples()]
    return df


def near_miss_keys(complaints):
    nm = complaints[complaints.kind != "true"]
    return {k: list(g.key) for k, g in nm.groupby(["clip_id", "lang"])}


def qvh_pairs(ann_path, feat_dir):
    out = []
    for line in Path(ann_path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        f = Path(feat_dir) / f"{r['vid']}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            feats = z["features"].astype(np.float32)
        s, e = r["relevant_windows"][0]
        rows = feats[int(s // 2):max(int(s // 2) + 1, int(np.ceil(e / 2)))]  # 2 s per row, at least one row
        if len(rows):
            out.append((str(r["qid"]), rows))
    return out
