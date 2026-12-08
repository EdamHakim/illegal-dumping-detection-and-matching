"""Train the temporal head, turn score curves into (yes/no, onset), tune tau and shift, cross-validate."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from detection.head import TemporalHead, head_loss
from detection.metrics import score_detections
from detection.sampling import STEP
from detection.targets import step_targets


HEAD_VERSION = 2  # bump when TemporalHead or fit_head changes: prev_matches then refuses heads saved before


@dataclass
class HeadConfig:
    hidden: int = 128
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch: int = 16
    pos_len: float = 4.0
    video_weight: float = 0.5
    dropout: float = 0.2
    split: int = 0  # > 0: two-stream (mid fusion) head, split at this feature index


def _batch(seqs, device):
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, seqs[0].shape[1])
    pad = torch.ones(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.as_tensor(s)
        pad[i, :len(s)] = False
    return x.to(device), pad.to(device)


def fit_head(feats, labels, cfg, device, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = labels.reset_index(drop=True)
    in_dim = feats[rows.clip_id[0]].shape[1]
    model = TemporalHead(in_dim, cfg.hidden, dropout=cfg.dropout, split=cfg.split).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tg = [step_targets(len(feats[r.clip_id]), r.onset, bool(r.label), cfg.pos_len) for r in rows.itertuples()]
    for _ in range(cfg.epochs):
        model.train()
        for b in np.array_split(rng.permutation(len(rows)), max(1, int(np.ceil(len(rows) / cfg.batch)))):
            x, pad = _batch([feats[rows.clip_id[i]] for i in b], device)
            y = torch.zeros(pad.shape, device=device)
            m = torch.zeros(pad.shape, dtype=torch.bool, device=device)
            for j, i in enumerate(b):
                n = len(tg[i][0])
                y[j, :n] = torch.as_tensor(tg[i][0])
                m[j, :n] = torch.as_tensor(tg[i][1])
            vl = torch.as_tensor(rows.label.to_numpy(float)[b], dtype=torch.float32, device=device)
            loss = head_loss(model(x, pad), y, m, pad, vl, cfg.video_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # unclipped, a late step can collapse it to 0.5
            opt.step()
    return model.eval()


@torch.no_grad()
def predict_curves(model, feats, clip_ids, device):
    model.eval()
    out = {}
    for c in clip_ids:
        x, pad = _batch([feats[c]], device)
        out[c] = torch.sigmoid(model(x, pad))[0].cpu().numpy()
    return out


def decide(curve, tau, shift, step=STEP):
    curve = np.asarray(curve)
    if curve.max() < tau:
        return False, float("nan")
    return True, min(max(0.0, float(np.argmax(curve >= tau)) * step + shift), (len(curve) - 1) * step)


def predictions_table(curves, labels, tau, shift):
    split = labels.set_index("clip_id")["split"]
    rows = []
    for c, curve in curves.items():
        is_dump, onset = decide(curve, tau, shift)
        rows.append({"clip_id": c, "split": split[c], "score": float(np.max(curve)), "is_dump": is_dump,
                     "onset": onset})
    return pd.DataFrame(rows, columns=["clip_id", "split", "score", "is_dump", "onset"])


def tune_tau_shift(curves, labels, dt=5.0, taus=np.round(np.arange(0.05, 0.96, 0.05), 2),
                   shifts=np.arange(-3.0, 3.01, 0.5), f1_tol=0.01):
    lab = labels.set_index("clip_id").loc[list(curves)]
    ends = np.array([(len(c) - 1) * STEP for c in curves.values()])  # onsets capped as in decide
    grid = []
    for tau in taus:
        hits = [decide(c, tau, 0.0) for c in curves.values()]
        is_dump = np.array([h[0] for h in hits])
        base = np.array([h[1] for h in hits])
        for s in shifts:
            df = pd.DataFrame({"label": lab.label.to_numpy(bool), "onset": lab.onset.to_numpy(float),
                               "is_dump": is_dump, "pred_onset": np.clip(base + s, 0.0, ends)})
            m = score_detections(df, dt)
            grid.append((m["f1"], m["D"] if m["tp"] else np.inf, float(tau), float(s)))
    # within f1_tol of the best F1, keep the lowest D: F1 alone drifts to late shifts the +10 s window forgives
    best = max(g[0] for g in grid)
    f1, _, tau, shift = min((g for g in grid if g[0] >= best - f1_tol), key=lambda g: (g[1], -g[0], abs(g[3]), -g[2]))
    return tau, shift, f1


def cross_validate(feats, labels, folds, cfg, device, seed=0):
    lab = labels.set_index("clip_id").loc[folds.index].rename_axis("clip_id").reset_index()
    oof = {}
    for k in sorted(folds.unique()):
        te = folds.index[folds == k]
        model = fit_head(feats, lab[~lab.clip_id.isin(te)], cfg, device, seed)
        oof.update(predict_curves(model, feats, list(te), device))
    return oof


def save_head(path, model, cfg, tau, shift, in_dim):
    torch.save({"state": model.state_dict(), "cfg": asdict(cfg), "tau": tau, "shift": shift, "in_dim": in_dim,
                "version": HEAD_VERSION}, path)


def load_head(path, device):
    d = torch.load(path, map_location=device, weights_only=False)
    cfg = HeadConfig(**d["cfg"])
    model = TemporalHead(d["in_dim"], cfg.hidden, dropout=cfg.dropout, split=cfg.split).to(device)
    model.load_state_dict(d["state"])
    return model.eval(), cfg, d["tau"], d["shift"]


def fuse_features(a, b):
    """Per clip, the two backbones' step features side by side, cut to the shorter (lengths can differ by a step)."""
    out = {}
    for c in a:
        n = min(len(a[c]), len(b[c]))
        out[c] = np.concatenate([a[c][:n], b[c][:n]], axis=1).astype(np.float32)
    return out


def average_curves(a, b):
    """Late fusion: per clip, the mean of two heads' probability curves, cut to the shorter length."""
    out = {}
    for c in a:
        n = min(len(a[c]), len(b[c]))
        out[c] = ((np.asarray(a[c][:n]) + np.asarray(b[c][:n])) / 2).astype(np.float32)
    return out


def prev_matches(prev, arm, folds):
    """True only if a previous run saved every file of `arm`, used exactly these folds and this HEAD_VERSION."""
    need = [f"head_{arm}.pt", f"cv_{arm}.json", f"predictions_{arm}.csv", f"oof_curves_{arm}.npz",
            f"test_curves_{arm}.npz", "folds.csv"]
    if not all((prev / f).exists() for f in need):
        return False
    old = pd.read_csv(prev / "folds.csv", dtype={"clip_id": str}).set_index("clip_id")["fold"]
    if old.sort_index().to_dict() != folds.sort_index().to_dict():
        return False
    return torch.load(prev / f"head_{arm}.pt", map_location="cpu", weights_only=False).get("version") == HEAD_VERSION
