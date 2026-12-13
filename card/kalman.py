"""Steady-state Kalman filter with a constant-velocity force model (causal, real-time).

State per DoF: z = [f, df/dt]^T,  z_{t+1} = A z_t + w,  w ~ N(0, q G G^T),  G = [dt^2/2, dt]^T
Observation:   y_t = [1, 0] z_t + v,  v ~ N(0, r).
The steady-state gain K solves the discrete algebraic Riccati equation (DARE); because the model
is observable and (A, G) is stabilisable, the closed-loop matrix (I - K H) A has spectral radius < 1,
so the filter is BIBO-stable and its group delay is fixed and computable.
"""
import numpy as np
from scipy.linalg import solve_discrete_are


def steady_state_gain(dt, q, r):
    A = np.array([[1.0, dt], [0.0, 1.0]])
    G = np.array([[dt * dt / 2.0], [dt]])
    Q = q * (G @ G.T)
    H = np.array([[1.0, 0.0]])
    P = solve_discrete_are(A.T, H.T, Q, np.array([[r]]))
    S = H @ P @ H.T + r
    K = P @ H.T / S
    return A, H, K


def kalman_filter(y, dt=0.1, q=1.0, r=0.01):
    """Filter each column of y (T, F) independently with the steady-state gain."""
    A, H, K = steady_state_gain(dt, q, r)
    T, F = y.shape
    out = np.empty_like(y)
    for j in range(F):
        z = np.array([y[0, j], 0.0])
        for t in range(T):
            z = A @ z
            z = z + (K[:, 0] * (y[t, j] - z[0]))
            out[t, j] = z[0]
    return out


def closed_loop_radius(dt, q, r):
    A, H, K = steady_state_gain(dt, q, r)
    M = (np.eye(2) - K @ H) @ A
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def filter_by_trial(pred, trials, **kw):
    out = np.empty_like(pred)
    for t in np.unique(trials):
        m = trials == t
        out[m] = kalman_filter(pred[m], **kw)
    return out
