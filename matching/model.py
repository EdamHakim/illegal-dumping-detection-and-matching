"""Fusion scorer: CLIP cosine between the complaint and an act, plus a trained correction that starts at zero.

A text adapter nudges the complaint embedding and the complaint attends over the act's frame steps. Both start
as "no change" (uniform attention = the mean of the steps), so an untrained model, or `alpha = 0`, scores exactly
like zero-shot; `alpha` sets how much of the learned correction is used at inference.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class FusionScorer(nn.Module):
    def __init__(self, dim=512, hidden=256, dropout=0.1):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.q = nn.Linear(dim, hidden, bias=False)
        nn.init.zeros_(self.q.weight)
        self.k = nn.Linear(dim, hidden, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.alpha = 1.0

    @property
    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)  # bounded so sigmoid(score) never saturates everywhere

    def forward(self, text, acts, pad):
        t = F.normalize(text + self.alpha * self.adapter(text), dim=-1)                       # Q,D
        logit = self.alpha * torch.einsum("qh,ath->qat", self.q(t), self.k(acts)) / self.k.out_features ** 0.5
        w = logit.masked_fill(pad[None], float("-inf")).softmax(-1)                             # Q,A,T
        pooled = F.normalize(torch.einsum("qat,atd->qad", w, acts), dim=-1)
        return self.scale * (t[:, None] * pooled).sum(-1)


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
