import numpy as np
import pytest

from detection.sampling import (clip_frame_indices, load_features, read_frames, save_features, step_times,
                                video_meta)
from paths import DATA

VID1 = DATA / "MIVIA-IWDD-500/train/videos/vid0001.mp4"
needs_data = pytest.mark.skipif(not VID1.exists(), reason="real data not present")


@pytest.mark.parametrize("d,n", [(2.0, 4), (2.1, 5), (0.2, 1), (2.9, 6)])
def test_step_times(d, n):
    t = step_times(d)
    assert len(t) == n and t[0] == 0.0 and np.allclose(np.diff(t), 0.5)


def test_clip_indices_centred():
    i = clip_frame_indices(5.0, 20, 400)
    assert len(i) == 16 and i[0] == 68 and i[-1] == 128 and i[8] == 100


@pytest.mark.parametrize("t", [0.0, 19.9])
def test_clip_indices_clipped(t):
    i = clip_frame_indices(t, 20, 400)
    assert i.min() >= 0 and i.max() <= 399 and (np.diff(i) >= 0).all()


@needs_data
def test_read_frames_repeats_and_order():
    f = read_frames(VID1, [5, 0, 0])
    assert len(f) == 3 and f[0].ndim == 3 and np.array_equal(f[1], f[2])


@needs_data
def test_read_frames_past_end_gives_last_frame():
    fps, n, _ = video_meta(VID1)
    f = read_frames(VID1, [n - 1, n + 50])
    assert np.array_equal(f[0], f[1])


def test_unreadable_raises_with_clip_name(tmp_path):
    bad = tmp_path / "vid9999.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="vid9999"):
        read_frames(bad, [0])


def test_features_roundtrip(tmp_path):
    x = np.random.rand(7, 512).astype(np.float32)
    save_features(tmp_path / "a" / "vid0001.npz", x)
    y = load_features(tmp_path / "a", "vid0001")
    assert y.dtype == np.float32 and y.shape == (7, 512) and np.allclose(x, y, atol=1e-3)


@needs_data
def test_read_frames_downscaled_to_short_side():
    f = read_frames(VID1, [0, 3], short=64)
    assert min(f[0].shape[:2]) == 64 and f[0].shape == f[1].shape
