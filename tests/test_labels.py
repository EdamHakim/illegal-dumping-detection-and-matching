import shutil

import pytest

import paths
from complaints import labels
from complaints.labels import load_labels

pytestmark = pytest.mark.skipif(not (paths.DATA / "MIVIA-IWDD-500/train/labels").is_dir(), reason="real data not present")


needs_fixes = pytest.mark.skipif(not (paths.DATA / "MIVIA-IWDD-500/labels_fixes.json").exists(),
                                 reason="labels_fixes.json missing (see README)")


def test_counts():
    df = load_labels()
    assert len(df) == 500
    assert df.groupby("split").label.sum().to_dict() == {"test": 50, "train": 200}


def test_normal_has_no_onset():
    df = load_labels()
    assert df.loc[~df.label, "onset"].isna().all()


def test_split_filter():
    assert set(load_labels("test").split) == {"test"}


def test_fix_applied(tmp_path, monkeypatch):
    src = paths.DATA / "MIVIA-IWDD-500"
    for f in src.glob("*/labels/*.json"):
        dst = tmp_path / "MIVIA-IWDD-500" / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
    (tmp_path / "MIVIA-IWDD-500" / "labels_fixes.json").write_text('{"vid0481": {"timestamp": 7, "note": "t"}}')
    monkeypatch.setattr(labels, "DATA", tmp_path)
    assert load_labels().set_index("clip_id").loc["vid0481", "onset"] == 7.0


@needs_fixes
def test_onsets_inside_clip():
    d = load_labels().query("label")
    bad = d[(d.onset < 0) | (d.onset >= d.duration)]
    assert bad.empty, bad[["clip_id", "onset", "duration"]].to_string()


@needs_fixes
def test_onsets_inside_video():
    """Label durations can include the audio track (vid0185: 12.32 s label, 11.85 s of video), so check the real stream."""
    import cv2
    bad = []
    for r in load_labels().query("label").itertuples():
        cap = cv2.VideoCapture(str(r.video_path))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not 0 <= r.onset < dur:
            bad.append((r.clip_id, r.onset, round(dur, 2)))
    assert not bad, bad
