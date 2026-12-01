"""Fusion scorer: the complaint embedding attends over an act's frame steps and gives one match logit."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class FusionScorer(nn.Module):
    def __init__(self, dim=512, hidden=256, heads=4, dropout=0.1):
        super().__init__()
        self.q = nn.Linear(dim, hidden)
        self.kv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.t = nn.Linear(dim, hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, text, acts, pad):
        Q, (A, T, _) = len(text), acts.shape
        q = self.q(text)[:, None, None, :].expand(Q, A, 1, -1).reshape(Q * A, 1, -1)
        kv = self.kv(acts)[None].expand(Q, A, T, -1).reshape(Q * A, T, -1)
        att, _ = self.attn(q, kv, kv, key_padding_mask=pad[None].expand(Q, A, T).reshape(Q * A, T))
        att = att.reshape(Q, A, -1)
        t = self.t(text)[:, None, :].expand(Q, A, -1)
        return self.mlp(torch.cat([att, t, att * t], -1)).squeeze(-1)


def pad_acts(acts):
    T = max(len(a) for a in acts)
    x = torch.zeros(len(acts), T, acts[0].shape[1])
    pad = torch.ones(len(acts), T, dtype=torch.bool)
    for i, a in enumerate(acts):
        x[i, :len(a)] = torch.as_tensor(np.asarray(a, np.float32))
        pad[i, :len(a)] = False
    return x, pad


def contrastive_loss(scores, target):
    loss = F.cross_entropy(scores, target)
    if scores.shape[0] == scores.shape[1] and torch.equal(target, torch.arange(len(target), device=target.device)):
        loss = (loss + F.cross_entropy(scores.T, target)) / 2
    return loss


def margin_loss(true, near, margin=1.0):
    return F.relu(margin - (true[:, None] - near)).mean()


def zero_shot_scores(text, acts):
    t = text / np.linalg.norm(text, axis=1, keepdims=True).clip(1e-12)
    a = np.stack([np.asarray(x).mean(0) for x in acts])
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
    return t @ a.T
