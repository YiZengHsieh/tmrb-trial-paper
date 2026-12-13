"""Covariance-additive synthesis (CAS) of multi-DoF training data from single-DoF recordings.

Model: x(t) = sum_k A_k s_k(t) + n(t) with mutually independent, zero-mean DoF sources and noise.
Then E[x x^T] = sum_k A_k Sigma_k A_k^T + Sigma_n, so the covariance of a K-finger contraction equals
the sum of the K single-finger covariances minus (K-1) copies of the rest (noise) covariance.
The force vector adds in the same way.  Signal-level superposition x_i + x_j (as in additive EMG
augmentation) has expected covariance C_i + C_j + C_n but carries zero-mean cross terms whose
variance decays as 1/W with the window length W; synthesising directly in the covariance domain
removes these cross terms exactly.
"""
import numpy as np

from .riemann import floor_eig


def rest_statistics(covs, forces, thr=0.05):
    """Rest covariance/force: windows whose normalised force norm is below thr."""
    m = np.linalg.norm(forces, axis=1) < thr
    if m.sum() < 10:
        m = np.argsort(np.linalg.norm(forces, axis=1))[: max(10, len(forces) // 20)]
    return covs[m].mean(0), forces[m].mean(0)


def synthesize(covs, forces, groups, n_samples, rng, kmax=4, rest=None, mode="cov",
               feats=None):
    """Draw n_samples synthetic multi-DoF windows.

    covs   : (N, d, d) single-DoF window covariances
    forces : (N, F) normalised forces of those windows
    groups : (N,) integer id of the active DoF (finger) of each window
    mode   : "cov"  -> covariance-domain superposition (CARD)
             "power"-> superposition of channel powers (diagonal only), used to build
                       additive-augmentation baselines on RMS features (pass feats=RMS)
    Returns synthetic (covs or rms), forces, and the number of combined DoFs per sample.
    """
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    if rest is None:
        rest = rest_statistics(covs if mode == "cov" else feats ** 2, forces)
    Cr, fr = rest
    out_x, out_f, out_k = [], [], []
    for _ in range(n_samples):
        k = rng.integers(2, min(kmax, len(ug)) + 1)
        gs = rng.choice(ug, size=k, replace=False)
        picks = [rng.choice(idx_by[g]) for g in gs]
        f = forces[picks].sum(0) - (k - 1) * fr
        if mode == "cov":
            x = covs[picks].sum(0) - (k - 1) * Cr
        else:
            p = (feats[picks] ** 2).sum(0) - (k - 1) * Cr
            x = np.sqrt(np.maximum(p, 1e-12))
        out_x.append(x)
        out_f.append(f)
        out_k.append(k)
    X = np.stack(out_x)
    if mode == "cov":
        X = floor_eig(X)
    return X, np.stack(out_f), np.array(out_k)
