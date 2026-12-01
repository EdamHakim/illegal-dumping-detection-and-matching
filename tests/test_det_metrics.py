import numpy as np
import pandas as pd
import pytest

from detection.metrics import (bootstrap_diff, chance_corrected, median_reference, random_reference,
                               score_detections)

NAN = float("nan")
# A dumping g=10 p=12; B dumping g=10 p=6; C dumping g=20 missed; D normal p=3; E normal silent
FIVE = pd.DataFrame({
    "label": [True, True, True, False, False],
    "onset": [10.0, 10.0, 20.0, NAN, NAN],
    "is_dump": [True, True, False, True, False],
    "pred_onset": [12.0, 6.0, NAN, 3.0, NAN],
})


def one(g, p):
    return pd.DataFrame({"label": [True], "onset": [g], "is_dump": [p is not None],
                         "pred_onset": [NAN if p is None else p]})


TOY200 = pd.DataFrame({"label": [True] * 100 + [False] * 100,
                       "onset": [5.0] * 100 + [NAN] * 100, "duration": [20.0] * 200})
X = np.random.default_rng(0).random(50)


def test_contest_dt5():
    m = score_detections(FIVE, dt=5)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == pytest.approx(2 / 3)
    assert m["D"] == pytest.approx(3.0) and m["D_norm"] == pytest.approx(0.7)


def test_contest_dt3_outside_window_is_fp_and_fn():
    m = score_detections(FIVE, dt=3)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 2)
    assert m["f1"] == pytest.approx(1 / 3)
    assert m["D"] == pytest.approx(2.0) and m["D_norm"] == pytest.approx(0.8)


@pytest.mark.parametrize("p,tp", [(5.0, 1), (4.5, 0), (20.0, 1), (20.5, 0)])
def test_window_edges(p, tp):  # one dumping video, g = 10, dt = 5
    assert score_detections(one(g=10.0, p=p), dt=5)["tp"] == tp


def test_no_tp():
    m = score_detections(one(g=10.0, p=None), dt=5)
    assert m["f1"] == 0.0 and np.isnan(m["D"]) and m["D_norm"] == 0.0


@pytest.mark.parametrize("f1,ns,want", [(0.5, 0.5, 0.0), (1.0, 0.4, 1.0), (0.4, 0.5, -0.2)])
def test_chance_corrected(f1, ns, want):
    assert chance_corrected(f1, ns) == pytest.approx(want)


def test_random_reference_reproducible_and_weak():
    a, b = random_reference(TOY200, seed=1), random_reference(TOY200, seed=1)
    assert a == b and 0.0 < a["f1"] < 0.5


def test_median_reference_clips_to_duration():
    out = median_reference(pd.DataFrame({"label": [True], "onset": [1.0], "duration": [3.0]}), 8.0)
    assert out.is_dump.all() and out.pred_onset.iloc[0] == 3.0


def test_bootstrap_identical_is_zero():
    s = lambda i: float(np.mean(X[i]))
    assert bootstrap_diff(s, s, len(X)) == (0.0, 0.0, 0.0)


def test_bootstrap_clear_gap_above_zero():
    d, lo, hi = bootstrap_diff(lambda i: 1.0 + 0 * len(i), lambda i: float(np.mean(X[i])), len(X))
    assert lo > 0
