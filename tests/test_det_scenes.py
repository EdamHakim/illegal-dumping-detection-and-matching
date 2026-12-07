import numpy as np
import pandas as pd
import pytest

from detection.scenes import closest_pairs, cross_split_pairs, make_folds, scene_groups, video_embedding


def _unit(v):
    return v / np.linalg.norm(v)


def blobs():  # 3 tight scenes of 4 clips each + 2 singletons, 512-d
    rng = np.random.default_rng(0)
    out = {}
    for s in range(3):
        c = rng.normal(size=512)
        for j in range(4):
            out[f"s{s}_{j}"] = _unit(c + 0.05 * rng.normal(size=512))
    out["lone_a"], out["lone_b"] = _unit(rng.normal(size=512)), _unit(rng.normal(size=512))
    return out


def toy_train(n):
    ev = ["normal", "static dumping", "dynamic dumping"]
    rows = []
    for i in range(n):
        lab = i % 2 == 1
        rows.append({"clip_id": f"vid{i:04d}", "label": lab, "event_type": ev[1 + (i // 2) % 2] if lab else ev[0]})
    groups = {r["clip_id"]: i // 4 for i, r in enumerate(rows)}
    return pd.DataFrame(rows), groups


def test_video_embedding_unit():
    e = video_embedding(np.random.default_rng(1).normal(size=(9, 512)))
    assert e.shape == (512,) and np.isclose(np.linalg.norm(e), 1.0)


def test_scene_groups_recover_blobs():
    g = scene_groups(blobs(), thr=0.95)
    assert len(set(g.values())) == 5 and g["s0_0"] == g["s0_3"] != g["s1_0"]
    assert sorted(set(g.values())) == list(range(5))


def test_closest_pairs_sorted_unique():
    p = closest_pairs(blobs(), top=10)
    assert len(p) == 10 and p.cos.is_monotonic_decreasing and not (p.a == p.b).any()
    assert not p.duplicated(["a", "b"]).any()


def test_folds_keep_groups_and_both_labels():
    labels, groups = toy_train(80)
    f = make_folds(labels, groups, k=5)
    assert set(f) == set(range(5))
    for gid in set(groups.values()):
        assert f[[c for c, x in groups.items() if x == gid]].nunique() == 1
    lab = labels.set_index("clip_id")["label"]
    for k in range(5):
        assert lab.loc[f[f == k].index].nunique() == 2


def test_folds_balanced_with_uneven_scenes():
    labels, _ = toy_train(400)
    sizes = np.random.default_rng(0).integers(1, 12, size=400)
    groups = dict(zip(labels.clip_id, np.repeat(np.arange(400), sizes)[:400]))
    f = make_folds(labels, groups, k=5).value_counts()
    assert f.max() - f.min() <= sizes.max()  # the real split gave 32 to 136 clips per fold when shuffled


def test_folds_deterministic():
    labels, groups = toy_train(80)
    assert make_folds(labels, groups).equals(make_folds(labels, groups))


def test_cross_split_pairs_only_train_test():
    rng = np.random.default_rng(2)
    a, b = _unit(rng.normal(size=8)), _unit(rng.normal(size=8))
    emb = {"vid0001": a, "vid0401": a.copy(), "vid0002": b, "vid0003": b.copy()}
    labels = pd.DataFrame({"clip_id": list(emb), "split": ["train", "test", "train", "train"]})
    out = cross_split_pairs(emb, labels, thr=0.99)
    assert list(out.columns) == ["train", "test", "cos"]
    assert out[["train", "test"]].values.tolist() == [["vid0001", "vid0401"]]
    assert out.cos.iloc[0] == pytest.approx(1.0, abs=1e-3)


def test_folds_reject_a_scene_bigger_than_a_fold():
    labels, groups = toy_train(80)
    giant = {c: (0 if i < 30 else g) for i, (c, g) in enumerate(groups.items())}
    with pytest.raises(ValueError, match="SCENE_THR"):
        make_folds(labels, giant, k=5)
