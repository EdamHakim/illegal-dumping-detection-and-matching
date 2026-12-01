"""The 0.5 s step grid, frame sampling and decoding, and the per-video feature files."""
import math
from pathlib import Path

import cv2
import numpy as np

STEP = 0.5


def step_times(duration, step=STEP):
    return np.arange(max(1, math.ceil(round(duration / step, 6)))) * step


def clip_frame_indices(t, fps, n_frames, n=16, stride=4):
    centre = round(t * fps)
    return np.clip(centre + (np.arange(n) - n // 2) * stride, 0, n_frames - 1)


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"{Path(path).stem}: cannot open video")
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n, n / fps


def read_frames(path, indices):
    """RGB frames in the order of `indices`, decoded once front to back; indices past the real end get the last frame."""
    wanted = set(int(i) for i in indices)
    last_needed = max(wanted)
    cap = cv2.VideoCapture(str(path))
    got, last, i = {}, None, 0
    while cap.isOpened() and i <= last_needed:
        ok, f = cap.read()
        if not ok:
            break
        last = f
        if i in wanted:
            got[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if last is None:
        raise ValueError(f"{Path(path).stem}: no frame could be decoded")
    tail = cv2.cvtColor(last, cv2.COLOR_BGR2RGB)
    return [got.get(int(k), tail) for k in indices]


def save_features(path, feats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=np.asarray(feats).astype(np.float16))


def load_features(feat_dir, clip_id):
    with np.load(Path(feat_dir) / f"{clip_id}.npz") as z:
        return z["features"].astype(np.float32)
