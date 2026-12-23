import numpy as np
import pandas as pd
import pytest

from matching.data import act_window, text_key
from matching.metrics import end_to_end_hits, pairwise_acc, ranking_metrics, tune_threshold
from matching.model import FusionScorer
from matching.train import (MatchConfig, cross_validate_matcher, fit_matcher, load_matcher, save_matcher, score,
                            search)


def synthetic_match(n_clips=20, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    feats, onsets, texts, rows = {}, {}, {}, []
    for i in range(n_clips):
        c = f"v{i:03d}"
        d = rng.normal(size=dim)
        x = rng.normal(scale=0.3, size=(40, dim)).astype(np.float32)
        x[10:30] += d
        feats[c], onsets[c] = x, 7.0
        for lang in ("en", "fr"):
            for ph in (1, 2):
                k = text_key(c, "true", ph, lang)
                texts[k] = (d + rng.normal(scale=0.3, size=dim)).astype(np.float32)
                rows.append({"clip_id": c, "split": "train", "kind": "true", "phrasing": ph, "lang": lang, "key": k})
            for nm in ("near_miss_1", "near_miss_2"):
                k = text_key(c, nm, float("nan"), lang)
                texts[k] = rng.normal(size=dim).astype(np.float32)
                rows.append({"clip_id": c, "split": "train", "kind": nm, "phrasing": float("nan"), "lang": lang,
                             "key": k})
    folds = pd.Series(np.arange(n_clips) % 4, index=list(feats))
    return feats, onsets, texts, pd.DataFrame(rows), folds


def test_ranking_hand_worked():
    s = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8], [0.5, 0.5, 0.1]])
    m = ranking_metrics(s, np.array([0, 0, 1]))   # ranks 1, 3, 2 (tie counts against)
    assert m["R@1"] == pytest.approx(1 / 3) and m["MRR"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 3)
    assert m["R@5"] == 1.0


def test_pairwise_acc():
    assert pairwise_acc(np.array([1.0, 0.0]), np.array([[0.5, 2.0], [-1.0, -2.0]])) == 0.75


@pytest.mark.parametrize("pos,neg", [([], [0.1]), ([0.3], []), ([], []), ([0.5, 0.5], [0.5])])
def test_threshold_always_finite(pos, neg):
    assert np.isfinite(tune_threshold(np.array(pos), np.array(neg)))


def test_threshold_separates():
    t = tune_threshold(np.array([0.8, 0.9]), np.array([0.1, 0.2]))
    assert 0.2 < t < 0.8


def test_end_to_end_hits():
    top = pd.DataFrame({"query": [0, 1, 2], "clip_id": ["v1", "v2", np.nan], "onset": [12.0, 5.0, np.nan]})
    gt = pd.DataFrame({"query": [0, 1, 2], "clip_id": ["v1", "v1", "v3"], "onset": [10.0, 5.0, 5.0]})
    assert end_to_end_hits(top, gt).tolist() == [True, False, False]


def test_matcher_learns_synthetic():
    feats, onsets, texts, comp, folds = synthetic_match(n_clips=20, seed=0)
    oof = cross_validate_matcher(feats, onsets, texts, comp, folds, MatchConfig(hidden=32, epochs=150, batch=8), "cpu")
    true = oof[oof.kind == "true"]
    r1 = np.mean([g.loc[g.score.idxmax(), "candidate"] == q[1] for q, g in true.groupby(["query", "clip_id"])])
    assert r1 > 0.5
    nm = oof[(oof.kind != "true") & (oof.candidate == oof.clip_id)]
    assert set(nm.kind) == {"near_miss_1", "near_miss_2"}


def test_cv_scores_each_alpha():
    feats, onsets, texts, comp, folds = synthetic_match(n_clips=8, seed=1)
    oof = cross_validate_matcher(feats, onsets, texts, comp, folds, MatchConfig(hidden=16, epochs=2, batch=4),
                                 "cpu", alphas=(0.0, 1.0))
    assert set(oof.alpha) == {0.0, 1.0}
    assert (oof.alpha == 0.0).sum() == (oof.alpha == 1.0).sum()


def test_search_sorted_and_threshold():
    m = FusionScorer(dim=8, hidden=16).eval()
    cand = pd.DataFrame({"clip_id": ["a", "b"], "onset": [3.0, 7.0], "det_prob": [1.0, 1.0]})
    acts = [np.ones((4, 8)), np.ones((4, 8))]
    raw = score(m, np.ones((1, 8)), acts, "cpu")[0]
    table, yes = search(np.ones(8), "aeb", m, cand, acts, {"aeb": raw.max()}, "cpu", use_det=False)
    assert table.score.to_numpy() == pytest.approx(np.sort(raw)[::-1])  # raw scores, no sigmoid
    assert raw.max() > 1 and yes
    _, no = search(np.ones(8), "aeb", m, cand, acts, {"aeb": raw.max() + 0.1}, "cpu", use_det=False)
    assert not no
    empty, yes2 = search(np.ones(8), "aeb", m, cand.iloc[:0], [], {"aeb": 0.0}, "cpu")
    assert empty.empty and not yes2


def test_search_det_prob_zero_ranks_last_finite():
    m = FusionScorer(dim=8, hidden=16).eval()
    cand = pd.DataFrame({"clip_id": ["a", "b"], "onset": [3.0, 7.0], "det_prob": [0.0, 1.0]})
    table, _ = search(np.ones(8), "aeb", m, cand, [np.ones((4, 8)), np.ones((4, 8))], {"aeb": 0.0}, "cpu")
    assert table.clip_id.tolist() == ["b", "a"] and np.isfinite(table.score).all()


@pytest.mark.parametrize("fusion", ["late", "mid", "early"])
def test_fit_and_search_every_arm(fusion):
    feats, onsets, texts, comp, folds = synthetic_match()
    cfg = MatchConfig(hidden=16, epochs=1, batch=4, fusion=fusion)
    m = fit_matcher(feats, onsets, texts, comp, list(folds.index), cfg, "cpu")
    assert type(m).__name__ == {"late": "FusionScorer", "mid": "FusionScorer", "early": "JointScorer"}[fusion]
    assert hasattr(m, "q") == (fusion == "mid")
    clips = list(folds.index[:3])
    acts = [act_window(feats[c], onsets[c]) for c in clips]
    s = score(m, np.stack([texts[k] for k in comp.key[:4]]), acts, "cpu")
    assert s.shape == (4, 3) and np.isfinite(s).all()
    cand = pd.DataFrame({"clip_id": clips, "onset": [onsets[c] for c in clips], "det_prob": 1.0})
    tb, _ = search(texts[comp.key.iloc[0]], comp.lang.iloc[0], m, cand, acts, {comp.lang.iloc[0]: 0.0}, "cpu")
    assert tb.score.is_monotonic_decreasing


@pytest.mark.parametrize("fusion", ["late", "mid", "early"])
def test_save_load_matcher_roundtrip(tmp_path, fusion):
    feats, onsets, texts, comp, folds = synthetic_match()
    cfg = MatchConfig(hidden=16, epochs=2, batch=4, pool=2, fusion=fusion)
    m = fit_matcher(feats, onsets, texts, comp, list(folds.index), cfg, "cpu")
    m.alpha = 0.5
    thr = {"en": 1.2, "fr": 0.9, "aeb": 0.7}
    path = tmp_path / f"matcher_{fusion}.pt"
    save_matcher(path, m, cfg, 16, "nllb33_clip", False, thr)
    m2, cfg2, meta = load_matcher(path, "cpu")
    assert cfg2 == cfg and m2.alpha == pytest.approx(0.5)
    assert meta == {"encoder": "nllb33_clip", "use_det": False, "thresholds": thr}
    clips = list(folds.index[:3])
    acts = [act_window(feats[c], onsets[c]) for c in clips]
    tx = np.stack([texts[k] for k in comp.key[:4]])
    assert np.allclose(score(m, tx, acts, "cpu"), score(m2, tx, acts, "cpu"))


def test_load_matcher_rejects_wrong_version(tmp_path):
    import torch
    from matching.train import MATCHER_VERSION
    cfg = MatchConfig(hidden=16, fusion="mid")
    m = FusionScorer(8, hidden=16)
    p = tmp_path / "bad.pt"
    save_matcher(p, m, cfg, 8, "mclip", False, {"en": 0.0})
    d = torch.load(p, weights_only=True)
    d["version"] = MATCHER_VERSION + 1
    torch.save(d, p)
    with pytest.raises(ValueError, match="Unsupported matcher checkpoint version"):
        load_matcher(p, "cpu")
