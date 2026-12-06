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


def _adapter(dim, hidden, dropout):
    a = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
    nn.init.zeros_(a[-1].weight)  # starts as "no change"
    nn.init.zeros_(a[-1].bias)
    return a


def _mean_weights(pad):
    keep = (~pad).float()
    return (keep / keep.sum(-1, keepdim=True).clamp(min=1))[None]                                # 1,A,T


def trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FusionScorer(nn.Module):
    def __init__(self, dim=512, hidden=256, dropout=0.1, attend=True):
        super().__init__()
        self.adapter = _adapter(dim, hidden, dropout)
        self.attend = attend
        if attend:  # attend=False is the late (two-tower) arm: text and video meet only at the final cosine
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
        if self.attend:
            logit = self.alpha * torch.einsum("qh,ath->qat", self.q(t), self.k(acts)) / self.k.out_features ** 0.5
            w = logit.masked_fill(pad[None], float("-inf")).softmax(-1)                         # Q,A,T
        else:
            w = _mean_weights(pad).expand(len(t), -1, -1)
        pooled = F.normalize(torch.einsum("qat,atd->qad", w, acts), dim=-1)
        return self.scale * (t[:, None] * pooled).sum(-1)


class JointScorer(nn.Module):
    """Early fusion: one transformer layer reads [text, step 1 .. step T] for every (complaint, act) pair.

    Score = zero-shot cosine (adapted text vs the act's mean step) + alpha x a correction read from the text token.
    The read-out and the adapter start at zero, so an untrained model scores exactly like zero-shot.
    """

    def __init__(self, dim=512, hidden=256, width=128, heads=4, dropout=0.1, max_steps=64):
        super().__init__()
        self.adapter = _adapter(dim, hidden, dropout)
        self.text_in, self.step_in = nn.Linear(dim, width), nn.Linear(dim, width)
        self.kind = nn.Embedding(2, width)          # 0 = text token, 1 = video step
        self.pos = nn.Embedding(max_steps, width)
        self.joint = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True)
        self.read = nn.Linear(width, 1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.alpha = 1.0

    @property
    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)

    def forward(self, text, acts, pad):
        t = F.normalize(text + self.alpha * self.adapter(text), dim=-1)                       # Q,D
        mean = F.normalize(torch.einsum("at,atd->ad", _mean_weights(pad)[0], acts), dim=-1)    # A,D
        base = self.scale * t @ mean.T                                                          # Q,A
        (Q, W), (A, T, _) = (len(t), self.read.in_features), acts.shape
        if T > self.pos.num_embeddings:
            raise ValueError(f"act has {T} steps, more than max_steps={self.pos.num_embeddings}")
        steps = self.step_in(acts) + self.kind.weight[1] + self.pos.weight[:T]                 # A,T,W
        tok = self.text_in(t) + self.kind.weight[0]                                             # Q,W
        seq = torch.cat([tok[:, None, None].expand(Q, A, 1, W), steps[None].expand(Q, A, T, W)], 2)
        mask = torch.cat([pad.new_zeros(A, 1), pad], 1)[None].expand(Q, A, T + 1)
        h = self.joint(seq.reshape(Q * A, T + 1, W), src_key_padding_mask=mask.reshape(Q * A, T + 1))[:, 0]
        return base + self.alpha * self.read(h).view(Q, A)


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
