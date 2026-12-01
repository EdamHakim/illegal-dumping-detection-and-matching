import json

import numpy as np
import pandas as pd
import pytest

from matching.data import act_window, load_complaints, near_miss_keys, pool_steps, qvh_pairs, text_key
from paths import DATA

needs_data = pytest.mark.skipif(not (DATA / "complaints/complaints.jsonl").exists(), reason="real data not present")


@pytest.fixture
def complaints_toy():
    rows = []
    for lang in ("en", "fr"):
        rows.append({"clip_id": "vid0001", "kind": "true", "phrasing": 1.0, "lang": lang})
        rows.append({"clip_id": "vid0001", "kind": "near_miss_1", "phrasing": float("nan"), "lang": lang})
        rows.append({"clip_id": "vid0001", "kind": "near_miss_2", "phrasing": float("nan"), "lang": lang})
    df = pd.DataFrame(rows)
    df["key"] = [text_key(r.clip_id, r.kind, r.phrasing, r.lang) for r in df.itertuples()]
    return df


def test_act_window_middle():
    x = np.arange(40)[:, None].astype(float)          # 20 s video
    w = act_window(x, 5.0)
    assert w[0, 0] == 6 and w[-1, 0] == 25 and len(w) == 20   # t = 3 .. 12.5


def test_act_window_at_start():
    assert len(act_window(np.zeros((40, 3)), 0.0)) == 16


@pytest.mark.parametrize("n,onset", [(6, 30.0), (6, 2.9), (1, 0.0)])
def test_act_window_never_empty(n, onset):
    assert len(act_window(np.zeros((n, 3)), onset)) >= 1


def test_pool_steps():
    x = np.arange(10, dtype=float)[:, None]
    assert pool_steps(x, 4)[:, 0].tolist() == [1.5, 5.5, 8.5]


def test_text_key():
    assert text_key("vid0001", "true", 2.0, "aeb") == "vid0001|true|2|aeb"
    assert text_key("vid0001", "near_miss_1", float("nan"), "fr") == "vid0001|near_miss_1|0|fr"


def test_near_miss_keys(complaints_toy):
    k = near_miss_keys(complaints_toy)
    assert sorted(k[("vid0001", "en")]) == ["vid0001|near_miss_1|0|en", "vid0001|near_miss_2|0|en"]


@needs_data
def test_real_complaint_keys_unique():
    c = load_complaints(DATA / "complaints/complaints.jsonl")
    assert len(c) == 4014 and c.key.is_unique


def test_qvh_pairs(tmp_path):
    ann = tmp_path / "ann.jsonl"
    ann.write_text(json.dumps({"qid": 7, "vid": "abc", "relevant_windows": [[4, 10]]}) + "\n"
                   + json.dumps({"qid": 8, "vid": "missing", "relevant_windows": [[0, 2]]}) + "\n")
    np.savez(tmp_path / "abc.npz", features=np.arange(20)[:, None].astype(np.float32))
    pairs = qvh_pairs(ann, tmp_path)
    assert len(pairs) == 1 and pairs[0][0] == "7" and pairs[0][1][:, 0].tolist() == [2, 3, 4]
