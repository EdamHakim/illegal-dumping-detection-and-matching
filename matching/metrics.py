"""Ranking, near-miss and end-to-end metrics for complaint matching, plus the yes/no threshold."""
import numpy as np
import pandas as pd


def per_query_ranks(scores, true_idx):
    scores = np.asarray(scores, float)
    true = scores[np.arange(len(scores)), true_idx]
    return (scores >= true[:, None]).sum(1)  # ties count against the true candidate


def ranking_metrics(scores, true_idx):
    r = per_query_ranks(scores, true_idx)
    return {"R@1": float(np.mean(r <= 1)), "R@5": float(np.mean(r <= 5)), "MRR": float(np.mean(1 / r))}


def pairwise_acc(true, near):
    return float(np.mean(np.asarray(true)[:, None] > np.asarray(near)))


def tune_threshold(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        side = pos if len(pos) else neg
        return float(side.mean()) if len(side) else 0.5
    u = np.unique(np.concatenate([pos, neg]))
    cands = (u[:-1] + u[1:]) / 2
    if not len(cands):
        return float((pos.mean() + neg.mean()) / 2)
    bal = [(np.mean(pos >= t) + np.mean(neg < t)) / 2 for t in cands]
    return float(cands[int(np.argmax(bal))])


def combine_det(score, det_prob):
    """Raw match score plus the log of the detector's probability (the log-scale form of match x detection)."""
    return np.asarray(score, float) + np.log(np.clip(np.asarray(det_prob, float), 1e-6, 1.0))


def top1_table(d, col="score"):
    """One row per query: its best-scoring candidate's score, and whether saying yes to it would be right."""
    top = d.loc[d.groupby("query")[col].idxmax()]
    return pd.DataFrame({"query": top["query"].to_numpy(), "lang": top.lang.to_numpy(), "top": top[col].to_numpy(),
                         "correct": ((top.kind == "true") & (top.candidate == top.clip_id)).to_numpy()})


def end_to_end_hits(top, gt, dt=5.0):
    m = gt.merge(top, on="query", suffixes=("_gt", "_top"), how="left")
    return ((m.clip_id_top == m.clip_id_gt) & (m.onset_top >= m.onset_gt - dt)
            & (m.onset_top <= m.onset_gt + 10)).to_numpy()
