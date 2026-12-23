import cv2
import pytest

from complaints.frames import contact_sheet, frame_times
from paths import DATA

VID1 = DATA / "MIVIA-IWDD-500/train/videos/vid0001.mp4"


@pytest.mark.parametrize("dur,onset,fps", [(5.77, 4, 30), (20.0, 0, 25), (10.0, 9, 25), (6.0, 3, 30),
                                           (2.9, 1, 23.98), (2.9, 2, 23.98), (79.83, 70, 30), (79.83, 79, 30)])
def test_frame_times_valid(dur, onset, fps):
    t = frame_times(dur, onset, fps)
    assert len(t) == 8 and t == sorted(t)
    assert len({round(x * fps) for x in t}) == 8
    assert 0 <= t[0] and t[-1] <= dur - 1 / fps


@pytest.mark.parametrize("onset", [14.06, 17, -1])
def test_frame_times_onset_out_of_clip_raises(onset):
    with pytest.raises(ValueError):
        frame_times(14.06, onset, 23.98)


def test_frame_times_layout():
    t = frame_times(20.0, 8, 25)
    assert sum(x < 8 for x in t) == 2 and sum(8 <= x <= 11 for x in t) == 4


def test_unreadable_video_names_clip(tmp_path):
    bad = tmp_path / "vid9999.mp4"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="vid9999"):
        contact_sheet(bad, 1.0, tmp_path / "o.jpg")


@pytest.mark.skipif(not VID1.exists(), reason="real data not present")
def test_real_sheet(tmp_path):
    out = contact_sheet(VID1, 4, tmp_path / "s.jpg")
    img = cv2.imread(str(out))
    assert out.exists() and img.shape[1] <= 4 * 480


@pytest.mark.parametrize("dur,onset", [(20.0, 8), (25.5, 18), (79.83, 40)])
def test_frame_times_no_near_duplicates(dur, onset):
    t = frame_times(dur, onset, 25)
    assert min(b - a for a, b in zip(t, t[1:])) >= 0.5, t
