"""Contest scoring (MIVIA illegal-dumping challenge), trivial references and paired bootstrap intervals."""
import numpy as np
import pandas as pd


def _score(label, onset, is_dump, pred, dt, after):
    label, is_dump = np.asarray(label, bool), np.asarray(is_dump, bool)
    onset, pred = np.asarray(onset, float), np.asarray(pred, float)
    with np.errstate(invalid="ignore"):
        inside = is_dump & label & (pred >= onset - dt) & (pred <= onset + after)
    tp = int(inside.sum())
    fp = int((is_dump & ~inside).sum())  # normal-video detections and out-of-window ones
    fn = int((label & ~inside).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    d = float(np.abs(pred[inside] - onset[inside]).mean()) if tp else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1,
            "D": d, "D_norm": max(0.0, 1 - d / 10) if tp else 0.0}


def score_detections(df, dt=5.0, after=10.0):
    return _score(df["label"], df["onset"], df["is_dump"], df["pred_onset"], dt, after)


def chance_corrected(f1, f1_noskill):
    return (f1 - f1_noskill) / (1 - f1_noskill)


def random_reference(labels, dt=5.0, n_draws=1000, seed=0):
    rng = np.random.default_rng(seed)
    lab, on, dur = labels["label"].to_numpy(bool), labels["onset"].to_numpy(float), labels["duration"].to_numpy(float)
    runs = [_score(lab, on, rng.random(len(lab)) < 0.5, rng.random(len(lab)) * dur, dt, 10.0) for _ in range(n_draws)]
    return {k: float(np.nanmean([r[k] for r in runs])) if k == "D" else float(np.mean([r[k] for r in runs]))
            for k in runs[0]}


def median_reference(labels, median_onset):
    out = labels.copy()
    out["is_dump"] = True
    out["pred_onset"] = np.minimum(median_onset, out["duration"].to_numpy(float))
    return out


def bootstrap_ci(stat, n_units, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, n_units, n_units)) for _ in range(n)]
    return float(stat(np.arange(n_units))), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def bootstrap_diff(stat_a, stat_b, n_units, n=2000, seed=0):
    return bootstrap_ci(lambda i: stat_a(i) - stat_b(i), n_units, n, seed)
