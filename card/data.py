"""Loaders for the window-level files produced by scripts/extract_*.py."""
import numpy as np


def load_hyser(path, base_windows=18):
    """Load one Hyser subject; forces are baseline-corrected per trial (median of the first
    ~2 s) and normalised per finger by the 95th percentile of |force| during that finger's
    own 1-DoF trials."""
    d = np.load(path)
    F = d["force"].astype(np.float64).copy()
    trial, widx, task, label = d["trial"], d["widx"], d["task"], d["label"]
    for t in np.unique(trial):
        m = trial == t
        b = m & (widx < base_windows)
        F[m] -= np.median(F[b], axis=0)
    one = task == "1dof"
    finger = np.array([int(s.replace("finger", "")) - 1 if s.startswith("finger") else -1 for s in label])
    scale = np.array([np.percentile(np.abs(F[one & (finger == k), k]), 95) for k in range(5)])
    F /= scale
    return dict(cov=d["cov"].astype(np.float64), rms=d["rms"].astype(np.float64), force=F,
                task=task, label=label, trial=trial, widx=widx, finger=finger, gidx=d["gidx"],
                scale=scale)


def active_fingers(F, trial, thr=0.25):
    """Fingers whose 95th-percentile |force| in a trial exceeds thr (normalised units)."""
    out = {}
    for t in np.unique(trial):
        m = trial == t
        out[int(t)] = tuple(np.flatnonzero(np.percentile(np.abs(F[m]), 95, axis=0) > thr))
    return out


def r2_per_dof(y, p):
    ss = ((y - p) ** 2).sum(0)
    st = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ss / np.maximum(st, 1e-12)


def nrmse_per_dof(y, p):
    rng = np.percentile(y, 99, axis=0) - np.percentile(y, 1, axis=0)
    return np.sqrt(((y - p) ** 2).mean(0)) / np.maximum(rng, 1e-12)
