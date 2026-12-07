"""Scene groups from CLIP features, so clips of one camera or event never sit in different CV folds."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from detection.sampling import read_frames, video_meta


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def video_embedding(feats):
    return _unit(_unit(np.asarray(feats, float)).mean(0))


def _cos(emb):
    ids = list(emb)
    m = np.stack([emb[c] for c in ids])
    return ids, m @ m.T


def closest_pairs(emb, top=40):
    ids, s = _cos(emb)
    i, j = np.triu_indices(len(ids), 1)
    order = np.argsort(-s[i, j], kind="stable")[:top]
    return pd.DataFrame({"a": [ids[i[k]] for k in order], "b": [ids[j[k]] for k in order],
                         "cos": s[i, j][order]}).reset_index(drop=True)


def scene_groups(emb, thr):
    ids, s = _cos(emb)
    parent = list(range(len(ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(*np.where(np.triu(s >= thr, 1))):
        parent[find(a)] = find(b)
    roots = {}
    return {c: roots.setdefault(find(k), len(roots)) for k, c in enumerate(ids)}


def make_folds(labels, groups, k=5):
    y = labels["label"].astype(str) + "|" + labels["event_type"].astype(str)
    g = labels["clip_id"].map(groups)
    if g.value_counts().max() > len(labels) / k:
        raise ValueError(f"largest scene has {g.value_counts().max()} of {len(labels)} clips, more than a fold: "
                         "raise SCENE_THR")
    folds = pd.Series(-1, index=labels["clip_id"].to_numpy(), name="fold")
    # no shuffle: sklearn 1.7 shuffles the per-group class counts but not the group ids, so groups were
    # placed by another group's counts (folds of 32 to 136 of 400 clips, unstratified)
    cv = StratifiedGroupKFold(k)
    for f, (_, te) in enumerate(cv.split(labels, y, g)):
        folds.iloc[te] = f
    return folds


def cross_split_pairs(emb, labels, thr):
    split = labels.set_index("clip_id")["split"]
    ids, s = _cos(emb)
    rows = [(ids[a], ids[b], s[a, b]) for a, b in zip(*np.where(np.triu(s >= thr, 1)))
            if {split[ids[a]], split[ids[b]]} == {"train", "test"}]
    rows = [(a, b, c) if split[a] == "train" else (b, a, c) for a, b, c in rows]
    return pd.DataFrame(rows, columns=["train", "test", "cos"]).sort_values("cos", ascending=False, ignore_index=True)


def pair_sheet(pairs, video_paths, out_png, n=20):
    import matplotlib.pyplot as plt
    pairs = pairs.head(n)
    fig, ax = plt.subplots(len(pairs), 2, figsize=(6, 1.8 * len(pairs)), squeeze=False)
    for r, row in enumerate(pairs.itertuples()):
        for c, clip in enumerate((row.a, row.b)):
            n_frames = video_meta(video_paths[clip])[1]
            ax[r, c].imshow(read_frames(video_paths[clip], [n_frames // 2])[0])
            ax[r, c].set_title(f"{clip}  cos {row.cos:.3f}", fontsize=7)
            ax[r, c].axis("off")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=80)
    plt.close(fig)
    return Path(out_png)
