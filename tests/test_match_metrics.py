import numpy as np
import pandas as pd

from matching.metrics import combine_det, top1_table, tune_threshold


def test_combine_det_finite_at_zero():
    s = combine_det(np.array([1.0, 1.0]), np.array([0.0, 1.0]))
    assert np.isfinite(s).all() and s[0] < s[1] and s[1] == 1.0


def test_top1_table_marks_correct_only_for_true_complaints():
    d = pd.DataFrame({"query": ["a", "a", "b", "b", "c", "c"], "clip_id": ["v1", "v1", "v1", "v1", "v2", "v2"],
                      "lang": "en", "kind": ["true", "true", "near", "near", "true", "true"],
                      "candidate": ["v1", "v2", "v1", "v2", "v1", "v2"], "score": [3, 1, 3, 1, 5, 2]})
    t = top1_table(d).set_index("query")
    assert t.correct.to_dict() == {"a": True, "b": False, "c": False}
    assert t.top.to_dict() == {"a": 3, "b": 3, "c": 5}


def test_threshold_from_top1_when_none_correct():
    t = top1_table(pd.DataFrame({"query": ["a"], "clip_id": ["v1"], "lang": "aeb", "kind": "true",
                                 "candidate": ["v2"], "score": [4.0]}))
    assert np.isfinite(tune_threshold(t.top[t.correct], t.top[~t.correct]))
