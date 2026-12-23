"""Train the fusion scorer on (act, complaint) pairs, cross-validate it, and search acts for a complaint."""
import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from matching.data import act_window, near_miss_keys, pool_steps
from matching.metrics import combine_det
from matching.model import FusionScorer, JointScorer, contrastive_loss, margin_loss, pad_acts


MATCHER_VERSION = 1


@dataclass
class MatchConfig:
    hidden: int = 256
    epochs: int = 60
    lr: float = 5e-4
    weight_decay: float = 1e-2
    batch: int = 32
    margin: float = 1.0
    nm_weight: float = 1.0
    jitter: float = 3.0
    pool: int = 1
    pretrain_epochs: int = 0
    fusion: str = "mid"  # where text and video meet: late (two-tower), mid (attention pooling), early (joint)


def _act(feats, onset, cfg):
    a = act_window(feats, onset)
    return pool_steps(a, cfg.pool) if cfg.pool > 1 else a


def _new(dim, cfg, device, init):
    if init is not None:
        return copy.deepcopy(init).to(device)
    arms = {"late": lambda: FusionScorer(dim, cfg.hidden, attend=False), "mid": lambda: FusionScorer(dim, cfg.hidden),
            "early": lambda: JointScorer(dim, cfg.hidden)}
    return arms[cfg.fusion]().to(device)


def fit_matcher(feats, onsets, texts, complaints, clip_ids, cfg, device, seed=0, init=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim = len(next(iter(texts.values())))
    model = _new(dim, cfg, device, init)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    true = complaints[(complaints.kind == "true") & complaints.clip_id.isin(clip_ids)]
    by_clip = {c: g for c, g in true.groupby("clip_id")}
    nm = near_miss_keys(complaints)
    clips = [c for c in clip_ids if c in by_clip]
    for _ in range(cfg.epochs):
        model.train()
        order = rng.permutation(clips)
        for s in range(0, len(order), cfg.batch):
            b = order[s:s + cfg.batch]
            rows = [by_clip[c].iloc[rng.integers(len(by_clip[c]))] for c in b]
            acts = [_act(feats[c], onsets[c] + rng.uniform(-cfg.jitter, cfg.jitter), cfg) for c in b]
            nmk = [nm[(r.clip_id, r.lang)][:2] for r in rows]
            t = torch.as_tensor(np.stack([texts[r.key] for r in rows] + [texts[k] for ks in nmk for k in ks]),
                                device=device)
            x, pad = pad_acts(acts)
            sc = model(t, x.to(device), pad.to(device))
            B = len(b)
            idx = torch.arange(B, device=device)
            loss = contrastive_loss(sc[:B], idx)
            near = sc[B:].reshape(B, 2, B)[idx, :, idx]
            loss = loss + cfg.nm_weight * margin_loss(sc[idx, idx], near, cfg.margin)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def pretrain_qvh(pairs, texts, cfg, device, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = [p for p in pairs if p[0] in texts]
    model = FusionScorer(len(next(iter(texts.values()))), cfg.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for _ in range(cfg.pretrain_epochs):
        model.train()
        order = rng.permutation(len(pairs))
        for s in range(0, len(order), cfg.batch):
            b = [pairs[i] for i in order[s:s + cfg.batch]]
            x, pad = pad_acts([p[1] for p in b])
            t = torch.as_tensor(np.stack([texts[p[0]] for p in b]), device=device)
            loss = contrastive_loss(model(t, x.to(device), pad.to(device)), torch.arange(len(b), device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def score(model, text, acts, device, chunk=64):
    model.eval()
    x, pad = pad_acts(acts)
    x, pad = x.to(device), pad.to(device)
    text = torch.as_tensor(np.asarray(text, np.float32), device=device)
    return torch.cat([model(text[i:i + chunk], x, pad) for i in range(0, len(text), chunk)]).cpu().numpy()


def cross_validate_matcher(feats, onsets, texts, complaints, folds, cfg, device, seed=0, init_fn=None, alphas=(1.0,)):
    with_text = set(complaints.clip_id)  # vid0340/vid0358 and normal videos have no complaints
    out = []
    for k in sorted(folds.unique()):
        tr = [c for c in folds.index[folds != k] if c in with_text]
        te = [c for c in folds.index[folds == k] if c in with_text]
        if not te:
            continue
        model = fit_matcher(feats, onsets, texts, complaints, tr, cfg, device, seed,
                            init_fn() if init_fn else None)
        q = complaints[complaints.clip_id.isin(te)]
        tx, acts = np.stack([texts[key] for key in q.key]), [_act(feats[c], onsets[c], cfg) for c in te]
        for a in alphas:  # one fit per fold; alpha only changes inference
            model.alpha = a
            s = score(model, tx, acts, device)
            for i, r in enumerate(q.itertuples()):
                out += [(r.key, r.clip_id, r.lang, r.kind, c, float(s[i, j]), a) for j, c in enumerate(te)]
        model.alpha = 1.0
    return pd.DataFrame(out, columns=["query", "clip_id", "lang", "kind", "candidate", "score", "alpha"])


def search(text_emb, lang, model, candidates, acts, thresholds, device, use_det=True):
    if not len(candidates):
        return pd.DataFrame(columns=["clip_id", "onset", "score"]), False
    p = score(model, np.asarray(text_emb)[None], acts, device)[0]  # raw scale x cosine: no saturation
    if use_det:
        p = combine_det(p, candidates.det_prob.to_numpy(float))
    table = pd.DataFrame({"clip_id": candidates.clip_id.to_numpy(), "onset": candidates.onset.to_numpy(float),
                          "score": p}).sort_values("score", ascending=False, ignore_index=True, kind="stable")
    return table, bool(table.score.iloc[0] >= thresholds[lang])


def save_matcher(path, model, cfg, dim, encoder, use_det, thresholds):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": model.state_dict(),
        "cfg": asdict(cfg),
        "dim": int(dim),
        "alpha": float(model.alpha),
        "encoder": str(encoder),
        "use_det": bool(use_det),
        "thresholds": {str(k): float(v) for k, v in thresholds.items()},
        "version": MATCHER_VERSION,
    }, path)


def load_matcher(path, device):
    d = torch.load(path, map_location=device, weights_only=True)
    if d.get("version") != MATCHER_VERSION:
        raise ValueError(f"Unsupported matcher checkpoint version: {d.get('version')!r} (expected {MATCHER_VERSION})")
    cfg = MatchConfig(**d["cfg"])
    model = _new(d["dim"], cfg, device, None)
    model.load_state_dict(d["state"])
    model.alpha = float(d["alpha"])
    return model.eval(), cfg, {"encoder": d["encoder"], "use_det": bool(d["use_det"]), "thresholds": d["thresholds"]}
