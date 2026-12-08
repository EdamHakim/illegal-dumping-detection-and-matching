import numpy as np
import pytest
import torch

from detection.head import TemporalHead, head_loss
from detection.train import HeadConfig, load_head, save_head
from detection.targets import step_targets


def test_targets_hand_worked():  # 10 s video, onset 4 s
    y, m = step_targets(20, 4.0, True)
    assert m[:6].all() and (y[:6] == 0).all()          # t = 0..2.5
    assert not m[6:8].any()                            # t = 3, 3.5 ignored
    assert m[8:17].all() and (y[8:17] == 1).all()      # t = 4..8
    assert not m[17:].any()


def test_targets_normal_all_zero():
    y, m = step_targets(7, float("nan"), False)
    assert m.all() and (y == 0).all()


@pytest.mark.parametrize("n,onset", [(20, 12.0), (6, 2.0), (1, 0.0)])
def test_targets_onset_at_or_past_end(n, onset):
    y, m = step_targets(n, onset, True)
    assert len(y) == len(m) == n and y.dtype == np.float32


def test_head_small():
    assert sum(p.numel() for p in TemporalHead(768).parameters()) < 1_000_000


def test_head_padding_invariant():
    torch.manual_seed(0)
    h = TemporalHead(32).eval()
    x = torch.randn(1, 10, 32)
    padded = torch.cat([x, 100 * torch.randn(1, 6, 32)], 1)
    pad = torch.zeros(1, 16, dtype=torch.bool)
    pad[0, 10:] = True
    a = h(x, torch.zeros(1, 10, dtype=torch.bool))
    b = h(padded, pad)[:, :10]
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("split", [0, 512])
def test_head_cannot_see_where_the_clip_ends(split):
    """MIVIA clips stop soon after the act: a head that sees the clip's ends learns to score them as dumping."""
    torch.manual_seed(0)
    h = TemporalHead(1280, split=split).eval()
    x = torch.randn(1, 1, 1280).repeat(1, 12, 1)  # one step repeated: nothing but position differs
    out = h(x, torch.zeros(1, 12, dtype=torch.bool))
    assert torch.allclose(out, out[:, :1].expand_as(out), atol=1e-5)


def test_loss_ignores_masked_out_steps():
    target = torch.tensor([[0., 1., 0., 0.]])
    mask = torch.tensor([[True, True, False, False]])
    pad = torch.zeros(1, 4, dtype=torch.bool)
    lab = torch.tensor([1.])
    l1 = head_loss(torch.tensor([[-3., 3., -1., -2.]]), target, mask, pad, lab)
    l2 = head_loss(torch.tensor([[-3., 3., 0.5, -9.]]), target, mask, pad, lab)
    assert torch.isclose(l1, l2)


def test_two_stream_head_shape_and_size():
    m = TemporalHead(1280, split=512)
    x, pad = torch.randn(2, 7, 1280), torch.zeros(2, 7, dtype=torch.bool)
    assert m(x, pad).shape == (2, 7)
    n = sum(p.numel() for p in m.parameters())
    assert 480_000 < n < 530_000


def test_single_stream_head_unchanged():
    assert sum(p.numel() for p in TemporalHead(1280).parameters()) == sum(
        p.numel() for p in TemporalHead(1280, split=0).parameters())


def test_two_stream_head_save_load(tmp_path):
    cfg = HeadConfig(epochs=1, split=512)
    m = TemporalHead(1280, cfg.hidden, dropout=cfg.dropout, split=512)
    save_head(tmp_path / "h.pt", m, cfg, 0.5, 0.0, 1280)
    m2, cfg2, _, _ = load_head(tmp_path / "h.pt", "cpu")
    assert cfg2.split == 512
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
