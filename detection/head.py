"""Small temporal head: a dumping logit per 0.5 s step from frozen backbone features."""
import torch
import torch.nn.functional as F
from torch import nn


def _hold_last(h, pad):
    """Padded steps repeat the clip's last real step, so a convolution cannot see where the clip ends."""
    last = (~pad).sum(1) - 1
    return torch.where(pad.unsqueeze(-1), h[torch.arange(len(h), device=h.device), last].unsqueeze(1), h)


class TemporalHead(nn.Module):
    """Convolutions pad by repeating a clip's first and last steps (zeros would mark its ends; MIVIA clips stop soon
    after the act, so a head that sees the end learns to score it as dumping)."""

    def __init__(self, in_dim, hidden=128, n_conv=3, kernel=5, heads=4, dropout=0.2, split=0):
        super().__init__()
        self.split = split
        conv = lambda c: nn.Conv1d(c, c, kernel, padding=kernel // 2, padding_mode="replicate")
        if split:  # mid fusion: x[..., :split] and x[..., split:] get their own norm, projection and conv
            half = hidden // 2
            self.streams = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(d), nn.Linear(d, half), nn.Dropout(dropout)) for d in (split, in_dim - split))
            self.stream_convs = nn.ModuleList(conv(half) for _ in range(2))
        else:
            self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.Dropout(dropout))
        self.convs = nn.ModuleList(conv(hidden) for _ in range(n_conv))
        self.attn = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, pad):
        keep = (~pad).unsqueeze(-1).float()
        if self.split:
            hs = []
            for proj, conv, xs in zip(self.streams, self.stream_convs, (x[..., :self.split], x[..., self.split:])):
                h = _hold_last(proj(xs), pad)
                hs.append((h + F.gelu(conv(h.transpose(1, 2)).transpose(1, 2))) * keep)
            h = torch.cat(hs, -1)
        else:
            h = self.inp(x) * keep
        for conv in self.convs:
            h = _hold_last(h, pad)
            h = (h + F.gelu(conv(h.transpose(1, 2)).transpose(1, 2))) * keep  # padded steps stay zero
        h = self.attn(h, src_key_padding_mask=pad)
        return self.out(h).squeeze(-1)


def head_loss(logits, target, mask, pad, video_label, video_weight=0.5):
    use = mask & ~pad
    step = F.binary_cross_entropy_with_logits(logits[use], target[use]) if use.any() else logits.sum() * 0
    vmax = logits.masked_fill(pad, float("-inf")).max(1).values
    return step + video_weight * F.binary_cross_entropy_with_logits(vmax, video_label)
