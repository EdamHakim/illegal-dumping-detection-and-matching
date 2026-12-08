import numpy as np
import pandas as pd
import pytest
import torch

from detection.head import TemporalHead
from detection.train import (HeadConfig, average_curves, cross_validate, decide, fuse_features, load_head, prev_matches,
                             predictions_table, save_head,
                             tune_tau_shift)

NAN = float("nan")


def lab(*ids):
    return pd.DataFrame({"clip_id": list(ids), "split": "train", "label": True, "onset": 1.0, "duration": 1.0})


def early_labels():
    return pd.DataFrame({"clip_id": [f"d{i}" for i in range(6)] + [f"n{i}" for i in range(6)], "split": "train",
                         "label": [True] * 6 + [False] * 6, "onset": [10.0] * 6 + [NAN] * 6, "duration": 20.0})


def early_curves():  # dumping curves rise 1 s before the onset (t = 9 s, step 18); normal curves stay at 0.1
    out = {}
    for c in early_labels().clip_id:
        x = np.full(40, 0.1)
        if c.startswith("d"):
            x[18:] = 0.9
        out[c] = x
    return out


def synthetic(n=60, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=dim)
    feats, rows = {}, []
    for i in range(n):
        dump = i % 2 == 0
        steps = 40
        x = rng.normal(size=(steps, dim)).astype(np.float32)
        onset = float(rng.integers(4, 14)) if dump else NAN
        if dump:
            x[int(onset * 2):] += 2 * direction
        feats[f"v{i:03d}"] = x
        rows.append({"clip_id": f"v{i:03d}", "split": "train", "label": dump, "onset": onset, "duration": 20.0,
                     "event_type": "static dumping" if dump else "normal"})
    labels = pd.DataFrame(rows)
    folds = pd.Series(np.arange(n) % 5, index=labels.clip_id.to_numpy())
    return feats, labels, folds


def test_decide():
    c = np.array([0.1, 0.2, 0.7, 0.9, 0.3])
    assert decide(c, 0.5, 0.0) == (True, 1.0)
    assert decide(c, 0.5, -2.0) == (True, 0.0)            # floored at 0
    assert decide(c, 0.5, 5.0) == (True, 2.0)             # capped at the last step
    ok, on = decide(c, 0.95, 0.0)
    assert not ok and np.isnan(on)


def test_tune_caps_onsets_like_decide():
    # a fires at 9 s (true 0 s) and needs shift <= 1 unless capped at 9.5 s; b fires at 2 s (true 5 s), needs >= 2.5
    a, b = np.zeros(20), np.zeros(20)
    a[18:], b[4:] = 0.9, 0.9
    labels = pd.DataFrame({"clip_id": ["a", "b"], "label": [True, True], "onset": [0.0, 5.0]})
    tau, shift, f1 = tune_tau_shift({"a": a, "b": b}, labels, dt=0.5)
    assert f1 == 1.0 and shift >= 2.5


def test_tune_finds_known_shift():
    tau, shift, f1 = tune_tau_shift(early_curves(), early_labels(), dt=3)
    assert f1 == 1.0 and 0.1 < tau <= 0.9 and shift == 1.0  # every shift from -2 to 3 hits; +1 is exact (D = 0)


def test_tune_prefers_accurate_onsets_within_f1_tol():
    # 199 clips fire at their onset; one fires 6 s early and needs shift >= 1 to count, which costs every other clip 1 s
    curves = {}
    for i in range(200):
        x = np.zeros(40)
        x[20 if i else 8:] = 0.9
        curves[f"d{i}"] = x
    labels = pd.DataFrame({"clip_id": list(curves), "label": True, "onset": 10.0})
    tau, shift, f1 = tune_tau_shift(curves, labels)
    assert shift == 0.0 and f1 == pytest.approx(0.995)    # 0.005 below the best F1, D = 0
    assert tune_tau_shift(curves, labels, f1_tol=0.0)[1] == 1.0  # F1 alone takes the shift


def test_predictions_table_layout():
    t = predictions_table({"vid0001": np.array([0.2, 0.8])}, lab("vid0001"), 0.5, 0.0)
    assert list(t.columns) == ["clip_id", "split", "score", "is_dump", "onset"]
    assert t.iloc[0].score == pytest.approx(0.8) and t.iloc[0].onset == 0.5


def test_cv_learns_separable_synthetic():
    feats, labels, folds = synthetic(n=60, dim=16, seed=0)
    oof = cross_validate(feats, labels, folds, HeadConfig(hidden=32, epochs=30), "cpu")
    assert set(oof) == set(labels.clip_id)
    tau, shift, f1 = tune_tau_shift(oof, labels)
    assert f1 > 0.8


def test_save_load_roundtrip(tmp_path):
    m = TemporalHead(16, hidden=32)
    save_head(tmp_path / "h.pt", m, HeadConfig(hidden=32), 0.4, -0.5, 16)
    m2, cfg, tau, shift = load_head(tmp_path / "h.pt", "cpu")
    assert (tau, shift, cfg.hidden) == (0.4, -0.5, 32)


def test_fuse_features_concatenates_per_step():
    a = {"v1": np.ones((5, 3)), "v2": np.zeros((2, 3))}
    b = {"v1": np.full((5, 4), 2.0), "v2": np.ones((2, 4))}
    f = fuse_features(a, b)
    assert f["v1"].shape == (5, 7) and f["v1"].dtype == np.float32
    assert (f["v1"][:, :3] == 1).all() and (f["v1"][:, 3:] == 2).all()


def test_fuse_features_truncates_to_shorter():
    f = fuse_features({"v": np.ones((6, 2))}, {"v": np.ones((5, 3))})
    assert f["v"].shape == (5, 5)


def test_average_curves_truncates():
    out = average_curves({"a": np.array([0.2, 0.4, 0.6])}, {"a": np.array([0.4, 0.8])})
    assert np.allclose(out["a"], [0.3, 0.6]) and out["a"].dtype == np.float32


def _prev(tmp_path, folds, arm="clip", skip=None):
    for f in (f"cv_{arm}.json", f"predictions_{arm}.csv", f"oof_curves_{arm}.npz", f"test_curves_{arm}.npz"):
        if f != skip:
            (tmp_path / f).write_text("x")
    save_head(tmp_path / f"head_{arm}.pt", TemporalHead(4, hidden=8), HeadConfig(hidden=8), 0.5, 0.0, 4)
    folds.rename("fold").rename_axis("clip_id").to_csv(tmp_path / "folds.csv")
    return tmp_path


FOLDS = pd.Series([0, 1], index=["v1", "v2"])


def test_prev_matches_all_present(tmp_path):
    assert prev_matches(_prev(tmp_path, FOLDS), "clip", FOLDS)


def test_prev_matches_missing_curves(tmp_path):
    assert not prev_matches(_prev(tmp_path, FOLDS, skip="oof_curves_clip.npz"), "clip", FOLDS)


def test_prev_matches_other_folds(tmp_path):
    prev = _prev(tmp_path, FOLDS)
    assert not prev_matches(prev, "clip", pd.Series([1, 0], index=["v1", "v2"]))
    assert not prev_matches(prev, "clip", pd.Series([0, 1, 0], index=["v1", "v2", "v3"]))
    assert not prev_matches(prev, "videomae", FOLDS)


def test_prev_matches_refuses_heads_of_older_code(tmp_path):
    prev = _prev(tmp_path, FOLDS)
    d = torch.load(prev / "head_clip.pt", weights_only=False)
    del d["version"]  # saved before HEAD_VERSION: a different head or training, so it must be retrained
    torch.save(d, prev / "head_clip.pt")
    assert not prev_matches(prev, "clip", FOLDS)


def test_prev_matches_no_folds_file(tmp_path):
    prev = _prev(tmp_path, FOLDS)
    (prev / "folds.csv").unlink()
    assert not prev_matches(prev, "clip", FOLDS)
