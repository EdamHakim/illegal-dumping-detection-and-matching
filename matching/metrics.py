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


def end_to_end_hits(top, gt, dt=5.0):
    m = gt.merge(top, on="query", suffixes=("_gt", "_top"), how="left")
    return ((m.clip_id_top == m.clip_id_gt) & (m.onset_top >= m.onset_gt - dt)
            & (m.onset_top <= m.onset_gt + 10)).to_numpy()
