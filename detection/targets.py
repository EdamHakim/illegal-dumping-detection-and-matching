"""Per-step training targets from a single onset label."""
import numpy as np


def step_targets(n_steps, onset, label, pos_len=4.0, pre_margin=1.0, step=0.5):
    t = np.arange(n_steps) * step
    y = np.zeros(n_steps, np.float32)
    if not label:
        return y, np.ones(n_steps, bool)
    before = t < onset - pre_margin
    pos = (t >= onset) & (t <= onset + pos_len)
    y[pos] = 1.0
    return y, before | pos
