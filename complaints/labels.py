"""MIVIA-IWDD-500 labels as one table, with fixes from labels_fixes.json applied (originals are never edited)."""
import json

import numpy as np
import pandas as pd

from paths import DATA


def load_labels(split=None):
    root = DATA / "MIVIA-IWDD-500"  # DATA read at call time so tests can point it elsewhere
    fixes_file = root / "labels_fixes.json"
    fixes = json.loads(fixes_file.read_text(encoding="utf-8")) if fixes_file.exists() else {}
    rows = []
    for f in sorted(root.glob("*/labels/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        m, clip, sp = d["metadata"], f.stem, f.parent.parent.name
        ts = fixes.get(clip, {}).get("timestamp", d["timestamp"])
        is_dump = d["label"] == "true"
        rows.append({
            "clip_id": clip, "split": sp, "label": is_dump,
            "onset": float(ts) if is_dump else np.nan,
            "duration": m["duration"], "frame_rate": m["frame_rate"], "event_type": m["event_type"],
            "time_of_day": m["time_of_day"], "lighting": m["lighting"],
            "video_path": root / sp / "videos" / f"{clip}.mp4",
        })
    df = pd.DataFrame(rows)
    return df if split is None else df[df.split == split].reset_index(drop=True)
