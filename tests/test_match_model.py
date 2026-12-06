import numpy as np
import pytest
import torch

import torch.nn.functional as F

from matching.model import (FusionScorer, JointScorer, contrastive_loss, margin_loss, pad_acts, trainable_params,
                            zero_shot_scores)
from matching.text import load_text, save_text, translate


def test_translate_passes_english_through():
    assert translate(["a tyre"], "en", None, None) == ["a tyre"]


def test_text_roundtrip(tmp_path):
    save_text(tmp_path / "t.npz", ["a|true|1|en", "b|true|1|fr"], np.eye(2, 512))
    d = load_text(tmp_path / "t.npz")
    assert d["b|true|1|fr"][1] == 1.0 and d["a|true|1|en"].dtype == np.float32


def test_fusion_small_and_shaped():
    m = FusionScorer()
    assert sum(p.numel() for p in m.parameters()) < 1_000_000
    acts, pad = pad_acts([np.random.rand(n, 512) for n in (3, 20, 1, 7, 5)])
    assert m(torch.randn(3, 512), acts, pad).shape == (3, 5)


def test_fusion_pairs_independent_and_padding_invariant():
    torch.manual_seed(0)
    m = FusionScorer(dim=16, hidden=32).eval()
    a = [np.random.rand(4, 16).astype(np.float32), np.random.rand(9, 16).astype(np.float32)]
    t = torch.randn(2, 16)
    full = m(t, *pad_acts(a))
    alone = m(t[:1], *pad_acts(a[:1]))
    assert torch.allclose(full[0, 0], alone[0, 0], atol=1e-5)


def _acts(rng, dim=16):
    return [rng.random((n, dim)).astype(np.float32) for n in (4, 9, 1)]


def test_untrained_scorer_is_zero_shot():
    rng = np.random.default_rng(0)
    a, t = _acts(rng), rng.normal(size=(3, 16)).astype(np.float32)
    m = FusionScorer(dim=16, hidden=32).eval()
    s = m(torch.as_tensor(t), *pad_acts(a)).detach().numpy()
    assert np.allclose(s, 10 * zero_shot_scores(t, a), atol=1e-4)


def test_alpha_zero_is_zero_shot_after_training_step():
    rng = np.random.default_rng(0)
    a, t = _acts(rng), torch.randn(3, 16)
    m = FusionScorer(dim=16, hidden=32)
    m(t, *pad_acts(a)).sum().backward()
    torch.optim.SGD(m.parameters(), lr=1.0).step()
    m.eval()
    m.alpha = 0.0
    s = m(t, *pad_acts(a)).detach().numpy()
    assert np.allclose(s, m.scale.item() * zero_shot_scores(t.numpy(), a), atol=1e-4)


def test_scale_clamped():
    m = FusionScorer(dim=16, hidden=32)
    with torch.no_grad():
        m.log_scale.fill_(10.0)
    assert m.scale.item() <= 100.0


def test_margin_loss():
    assert margin_loss(torch.tensor([3.0]), torch.tensor([[0.0, 2.5]])).item() == pytest.approx(0.25)


def test_contrastive_prefers_diagonal():
    good = contrastive_loss(10 * torch.eye(4), torch.arange(4))
    bad = contrastive_loss(10 * (1 - torch.eye(4)), torch.arange(4))
    assert good < 0.01 < bad


def test_zero_shot():
    s = zero_shot_scores(np.eye(2, 4), [np.tile(np.eye(1, 4), (3, 1)), np.tile(np.eye(1, 4, 1), (2, 1))])
    assert np.allclose(s, np.eye(2))


@pytest.mark.skipif(not isinstance(__import__("huggingface_hub").try_to_load_from_cache(
    "openai/clip-vit-base-patch32", "config.json"), str), reason="CLIP weights not cached")
def test_encode_clip_text_real():
    from detection.backbones import load_clip
    from matching.text import encode_clip_text
    m, p = load_clip("cpu")
    e = encode_clip_text(["a man throws a bag", "a red van"], m, p, "cpu")
    assert e.shape == (2, 512) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)


def _arms():
    return [FusionScorer(attend=False), FusionScorer(), JointScorer()]


def test_untrained_arms_equal_zero_shot():
    t, acts = np.random.randn(3, 512).astype("float32"), [np.random.randn(5, 512).astype("float32") for _ in range(4)]
    x, pad = pad_acts(acts)
    for m in _arms():
        m.eval()
        s = m(torch.as_tensor(t), x, pad).detach().numpy()
        assert np.allclose(s, m.scale.item() * zero_shot_scores(t, acts), atol=1e-4)


def _nudge(m):
    # one optimiser step on random data, so every correction is non-zero
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    x, pad = pad_acts([np.random.randn(5, 512).astype("float32") for _ in range(3)])
    m(torch.randn(3, 512), x, pad).diagonal().sum().backward()
    opt.step()
    return m.eval()


@torch.no_grad()
def _check_padding(m):
    t = torch.randn(2, 512)
    short, long_ = np.random.randn(3, 512).astype("float32"), np.random.randn(5, 512).astype("float32")
    alone = m(t, *pad_acts([short]))[:, 0]
    padded = m(t, *pad_acts([short, long_]))[:, 0]
    assert torch.allclose(alone, padded, atol=1e-5)


def test_padding_does_not_change_score():
    for m in _arms():
        _check_padding(_nudge(m))


def test_trained_corrections_are_nonzero():
    t = torch.randn(2, 512)
    a = [np.random.randn(5, 512).astype("float32")]
    for m in _arms():
        m = _nudge(m)
        with torch.no_grad():
            base = m.scale.item() * zero_shot_scores(t.numpy(), a)
            assert not np.allclose(m(t, *pad_acts(a)).numpy(), base, atol=1e-4)


def test_late_arm_pools_by_mean_after_training():
    m = _nudge(FusionScorer(attend=False))
    t, a = torch.randn(2, 512), np.random.randn(5, 512).astype("float32")
    with torch.no_grad():
        tt = F.normalize(t + m.adapter(t), dim=-1)
        want = m.scale * (tt @ F.normalize(torch.as_tensor(a).mean(0), dim=0))
        assert torch.allclose(m(t, *pad_acts([a]))[:, 0], want, atol=1e-5)


def test_arm_sizes():
    sizes = [trainable_params(m) for m in _arms()]
    assert 200_000 < sizes[0] < 300_000 and 450_000 < sizes[1] < 600_000 and 450_000 < sizes[2] < 600_000
