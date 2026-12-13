"""Unit tests for the mathematical building blocks of CARD (run: python -m pytest -q)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from card.decoders import CARD  # noqa: E402
from card.kalman import closed_loop_radius, kalman_filter  # noqa: E402
from card.riemann import (distance_riemann, gaussian_embed, mean_riemann, recenter,  # noqa: E402
                          tangent_space)
from card.synth import synthesize  # noqa: E402


def rand_spd(n, rng, k=None):
    A = rng.standard_normal((k or 1, n, n))
    return A @ np.swapaxes(A, -1, -2) + n * np.eye(n)


def test_tangent_space_isometry_at_reference():
    rng = np.random.default_rng(0)
    P, C = rand_spd(5, rng)[0], rand_spd(5, rng)[0]
    t = tangent_space(C[None], P)[0]
    assert np.isclose(np.linalg.norm(t), distance_riemann(P, C), rtol=1e-8)


def test_karcher_mean_is_congruence_equivariant():
    rng = np.random.default_rng(1)
    Cs = rand_spd(4, rng, 20)
    A = rng.standard_normal((4, 4)) + 4 * np.eye(4)
    M1 = A @ mean_riemann(Cs) @ A.T
    M2 = mean_riemann(A @ Cs @ A.T)
    assert np.allclose(M1, M2, rtol=1e-5, atol=1e-6)


def test_recentering_maps_mean_to_identity():
    rng = np.random.default_rng(2)
    Cs = rand_spd(4, rng, 30)
    M = mean_riemann(Cs)
    assert np.allclose(mean_riemann(recenter(Cs, M)), np.eye(4), atol=1e-5)


def test_covariance_additivity_of_independent_sources():
    """E[cov(x_i + x_j)] = C_i + C_j for independent zero-mean sources."""
    rng = np.random.default_rng(3)
    n, T = 6, 200000
    A1, A2 = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    x1 = (A1 @ rng.standard_normal((2, T))).T
    x2 = (A2 @ rng.standard_normal((2, T))).T
    C1, C2, C12 = np.cov(x1.T), np.cov(x2.T), np.cov((x1 + x2).T)
    assert np.allclose(C12, C1 + C2, atol=0.05 * np.abs(C12).max())


def test_synthesis_shapes_and_spd():
    rng = np.random.default_rng(4)
    C = rand_spd(5, rng, 60)
    F = rng.standard_normal((60, 3))
    G = np.repeat(np.arange(3), 20)
    X, Y, K = synthesize(C, F, G, 50, rng, kmax=3)
    assert X.shape == (50, 5, 5) and Y.shape == (50, 3)
    assert np.all(np.linalg.eigvalsh(X) > 0) and set(K) <= {2, 3}


def test_gaussian_embedding_is_spd():
    rng = np.random.default_rng(5)
    C = rand_spd(3, rng)[0]
    G = gaussian_embed(C, rng.standard_normal(3))
    assert np.all(np.linalg.eigvalsh(G) > 0)


def test_kalman_is_stable_and_tracks_constant():
    assert closed_loop_radius(0.1, 5.0, 0.02) < 1.0
    y = np.ones((200, 2)) + 0.01 * np.random.default_rng(6).standard_normal((200, 2))
    out = kalman_filter(y, dt=0.1, q=5.0, r=0.02)
    assert np.allclose(out[-50:].mean(0), 1.0, atol=0.02)


def test_card_learns_additive_toy_problem():
    """Train on single-DoF covariances only, predict a two-DoF combination."""
    rng = np.random.default_rng(7)
    n = 8
    A = [rng.standard_normal((n, 2)) for _ in range(2)]
    noise = 0.1 * np.eye(n)

    def cov(f):
        return sum(fi * (a @ a.T) for fi, a in zip(f, A)) + noise

    C, F, G = [], [], []
    for g in range(2):
        for a in np.linspace(0, 1, 60):
            f = np.zeros(2)
            f[g] = a
            C.append(cov(f))
            F.append(f)
            G.append(g)
    m = CARD(d=None, head="ridge", n_synth=3.0, kmax=2).fit(np.array(C), np.array(F), np.array(G))
    test = np.array([cov([0.6, 0.5])])
    assert np.allclose(m.predict(test)[0], [0.6, 0.5], atol=0.2)
