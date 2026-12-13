"""SPD-manifold utilities used by CARD (affine-invariant geometry, batched with numpy)."""
import numpy as np


def _eig_apply(C, fn):
    w, V = np.linalg.eigh(C)
    return (V * fn(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def sym(C):
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def shrink(C, gamma=0.05):
    """Ledoit-Wolf-style shrinkage towards scaled identity: (1-g)C + g tr(C)/n I."""
    n = C.shape[-1]
    tr = np.trace(C, axis1=-2, axis2=-1)[..., None, None] / n
    return (1 - gamma) * C + gamma * tr * np.eye(n)


def floor_eig(C, rel=1e-4):
    """Project a symmetric matrix onto the SPD cone by flooring its eigenvalues."""
    w, V = np.linalg.eigh(sym(C))
    lo = rel * np.maximum(w.max(-1, keepdims=True), 1e-30)
    w = np.maximum(w, lo)
    return (V * w[..., None, :]) @ np.swapaxes(V, -1, -2)


def logm(C):
    return _eig_apply(C, np.log)


def expm(S):
    return _eig_apply(S, np.exp)


def powm(C, p):
    return _eig_apply(C, lambda w: np.power(w, p))


def mean_logeuclid(Cs, w=None):
    L = logm(Cs)
    return expm(np.average(L, axis=0, weights=w))


def mean_riemann(Cs, tol=1e-7, maxit=50):
    """Karcher mean under the affine-invariant metric (fixed-point / gradient iteration)."""
    M = mean_logeuclid(Cs)
    for _ in range(maxit):
        Mh, Mih = powm(M, 0.5), powm(M, -0.5)
        T = logm(Mih @ Cs @ Mih).mean(0)
        M = Mh @ expm(T) @ Mh
        if np.linalg.norm(T) < tol:
            break
    return sym(M)


def tangent_space(Cs, P):
    """Map SPD matrices to the tangent space at P and vectorise (upper triangle,
    off-diagonal entries weighted by sqrt(2) so that the Euclidean norm equals the
    affine-invariant distance to P)."""
    Pih = powm(P, -0.5)
    S = logm(Pih @ Cs @ Pih)
    n = S.shape[-1]
    iu = np.triu_indices(n)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return S[..., iu[0], iu[1]] * coef


def distance_riemann(A, B):
    Aih = powm(A, -0.5)
    w = np.linalg.eigvalsh(Aih @ B @ Aih)
    return np.sqrt((np.log(w) ** 2).sum(-1))


def recenter(Cs, M):
    """Parallel transport of a set of SPD matrices whose mean is M to the identity."""
    Mih = powm(M, -0.5)
    return Mih @ Cs @ Mih


def gaussian_embed(C, mu):
    """Embed N(mu, C) as an (n+1)x(n+1) SPD matrix [[C + mu mu^T, mu], [mu^T, 1]]."""
    n = C.shape[-1]
    out = np.zeros(C.shape[:-2] + (n + 1, n + 1))
    out[..., :n, :n] = C + mu[..., :, None] * mu[..., None, :]
    out[..., :n, n] = mu
    out[..., n, :n] = mu
    out[..., n, n] = 1.0
    return out
