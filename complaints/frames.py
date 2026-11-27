"""One contact sheet per dumping clip: 8 frames (2 before the onset, 4 from onset to onset+3 s, 2 after), 4x2 grid."""
from pathlib import Path

import cv2
import numpy as np

TILE_W = 480
CONTEXT_S = 4.0  # before/after frames come from at most this far outside the onset window


def _spread(lo, hi, k):
    """k distinct frame indices at the centres of k equal slices of [lo, hi], so neighbouring regions never touch."""
    if k == 0:
        return []
    w = (hi - lo + 1) / k
    return [lo + int((j + 0.5) * w) for j in range(k)]


def frame_times(duration, onset, fps):
    if not 0 <= onset < duration:
        raise ValueError(f"onset {onset} s is outside the clip (0 to {duration} s)")
    last = int(duration * fps) - 1  # last index whose time is <= duration - 1/fps
    o = min(int(round(onset * fps)), last)
    e = min(o + int(3 * fps), last)
    ctx = int(CONTEXT_S * fps)
    for pad in (ctx, last):  # near context first; whole clip if that leaves fewer than 8 frames
        regions = [(max(0, o - pad), o - 1), (o, e), (e + 1, min(last, e + pad))]
        size = [max(0, hi - lo + 1) for lo, hi in regions]
        take = [min(w, s) for w, s in zip((2, 4, 2), size)]
        for i in (1, 0, 2):  # frames an edge region cannot give go to the onset window first
            take[i] += min(size[i] - take[i], 8 - sum(take))
        if sum(take) == 8:
            break
    else:
        raise ValueError(f"clip has fewer than 8 frames ({last + 1})")
    idx = [i for (lo, hi), k in zip(regions, take) for i in _spread(lo, hi, k)]
    return [i / fps for i in idx]


def contact_sheet(video, onset, out):
    video, out = Path(video), Path(out)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or n <= 0:
            raise ValueError(f"{video.stem}: cannot read video {video}")
        try:
            times = frame_times(n / fps, onset, fps)
        except ValueError as e:
            raise ValueError(f"{video.stem}: {e}") from None
        tiles = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"{video.stem}: cannot read frame at {t:.2f} s")
            h, w = img.shape[:2]
            img = cv2.resize(img, (TILE_W, round(h * TILE_W / w)))
            label = f"t={t:.2f}s"
            cv2.putText(img, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
    finally:
        cap.release()
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    out.write_bytes(buf.tobytes())  # imencode + write_bytes: cv2.imwrite fails on some Windows paths
    return out
