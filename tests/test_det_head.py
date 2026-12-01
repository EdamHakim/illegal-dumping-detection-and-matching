import numpy as np
import pytest
import torch

from detection.head import TemporalHead, head_loss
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


def test_loss_ignores_masked_out_steps():
    target = torch.tensor([[0., 1., 0., 0.]])
    mask = torch.tensor([[True, True, False, False]])
    pad = torch.zeros(1, 4, dtype=torch.bool)
    lab = torch.tensor([1.])
    l1 = head_loss(torch.tensor([[-3., 3., -1., -2.]]), target, mask, pad, lab)
    l2 = head_loss(torch.tensor([[-3., 3., 0.5, -9.]]), target, mask, pad, lab)
    assert torch.isclose(l1, l2)
