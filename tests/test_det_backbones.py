from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from huggingface_hub import try_to_load_from_cache

import detection.backbones as backbones
from detection.backbones import (CLIP_REPO, DIMS, VIDEOMAE_REPO, extract_all, extract_video, kinetics_top5,
                                 load_clip, load_videomae, remap_videomae_state)
from detection.sampling import save_features, step_times, video_meta
from paths import DATA

VID1 = DATA / "MIVIA-IWDD-500/train/videos/vid0001.mp4"
needs_data = pytest.mark.skipif(not VID1.exists(), reason="real data not present")
needs_weights = pytest.mark.skipif(
    not (VID1.exists() and all(isinstance(try_to_load_from_cache(r, "config.json"), str)
                               for r in (CLIP_REPO, VIDEOMAE_REPO))),
    reason="weights or data not present")
P = "videomae.encoder.layer.0.attention.attention."


def fake_sd():
    return {P + "q_bias": torch.ones(4), P + "v_bias": 2 * torch.ones(4), P + "query.weight": torch.zeros(4, 4)}


def test_remap_5x_layout():
    out = remap_videomae_state(fake_sd(), {P + "query.bias", P + "key.bias", P + "value.bias", P + "query.weight"})
    assert set(out) == {P + "query.bias", P + "key.bias", P + "value.bias", P + "query.weight"}
    assert out[P + "query.bias"].eq(1).all() and out[P + "value.bias"].eq(2).all() and out[P + "key.bias"].eq(0).all()


def test_remap_noop_when_model_owns_q_bias():  # transformers 4.x layout
    sd = fake_sd()
    assert remap_videomae_state(sd, {P + "q_bias", P + "v_bias", P + "query.weight"}) is sd


def test_extract_all_skips_done_and_replaces_tmp(tmp_path):
    save_features(tmp_path / "vid0002.npz", np.zeros((2, 3)))
    (tmp_path / "vid0003.tmp.npz").write_bytes(b"half")
    calls = []
    fn = lambda p: calls.append(p.stem) or np.ones((2, 3))
    done = extract_all({c: Path(c + ".mp4") for c in ["vid0002", "vid0003"]}, tmp_path, fn)
    assert done == ["vid0003"] and calls == ["vid0003"]
    assert (tmp_path / "vid0003.npz").exists() and not (tmp_path / "vid0003.tmp.npz").exists()


def test_extract_all_redoes_corrupt_file(tmp_path):
    (tmp_path / "vid0004.npz").write_bytes(b"truncated")
    assert extract_all({"vid0004": Path("vid0004.mp4")}, tmp_path, lambda p: np.ones((1, 3))) == ["vid0004"]


class _Proc:  # stands in for the HF processors: returns a pixel tensor of the right batch size
    def __call__(self, images=None, return_tensors=None, **k):
        if isinstance(images, list) and images and isinstance(images[0], list):  # videomae: list of clips
            return SimpleNamespace(pixel_values=torch.zeros(len(images), 16, 3, 8, 8))
        return SimpleNamespace(pixel_values=torch.zeros(len(images), 3, 8, 8))


class _Model(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.p = torch.nn.Parameter(torch.zeros(1))

    def get_image_features(self, pixel_values):
        return torch.zeros(len(pixel_values), self.dim)

    def forward(self, pixel_values, output_hidden_states=False):
        return SimpleNamespace(hidden_states=[torch.zeros(len(pixel_values), 4, self.dim)])


@needs_data
@pytest.mark.parametrize("backbone", ["clip", "videomae"])
def test_extract_video_decodes_once(backbone, monkeypatch):
    calls = []
    real = backbones.read_frames
    monkeypatch.setattr(backbones, "read_frames", lambda p, i: calls.append(1) or real(p, i))
    out = extract_video(VID1, backbone, _Model(DIMS[backbone]), _Proc(), "cpu")
    assert len(calls) == 1 and out.shape == (len(step_times(video_meta(VID1)[2])), DIMS[backbone])


@needs_weights
def test_videomae_strict_load_and_sane_on_real_clip():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, proc = load_videomae(dev)
    assert "garbage collecting" in [k for k, _ in kinetics_top5(m, proc, VID1, dev)]


@needs_weights
def test_both_backbones_same_steps_on_real_clip():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, dur = video_meta(VID1)
    a = extract_video(VID1, "clip", *load_clip(dev), dev)
    b = extract_video(VID1, "videomae", *load_videomae(dev), dev)
    assert a.shape == (len(step_times(dur)), 512) and b.shape == (len(step_times(dur)), 768)
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_remap_skips_key_bias_when_model_has_none():  # transformers 5.20: key projection without bias
    out = remap_videomae_state(fake_sd(), {P + "query.bias", P + "value.bias", P + "query.weight"})
    assert set(out) == {P + "query.bias", P + "value.bias", P + "query.weight"}
