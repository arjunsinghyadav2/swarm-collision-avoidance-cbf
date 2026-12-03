"""Relative orbital motion: Hill-Clohessy-Wiltshire (HCW) model and frame maps.

State convention x = [x, y, z, vx, vy, vz] in the rotating RTN/LVLH frame of the chief
(x radial, y along-track, z cross-track).  HCW equations: Clohessy & Wiltshire (1960).
"""
import numpy as np
from scipy.linalg import expm


def hcw_matrices(n):
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3 * n * n
    A[5, 2] = -n * n
    A[3, 4] = 2 * n
    A[4, 3] = -2 * n
    B = np.vstack([np.zeros((3, 3)), np.eye(3)])
    return A, B


def hcw_stm(n, t):
    """Closed-form HCW state-transition matrix.  t scalar or array -> (...,6,6)."""
    t = np.asarray(t, float)
    s, c = np.sin(n * t), np.cos(n * t)
    P = np.zeros(t.shape + (6, 6))
    P[..., 0, 0] = 4 - 3 * c
    P[..., 0, 3] = s / n
    P[..., 0, 4] = 2 * (1 - c) / n
    P[..., 1, 0] = 6 * (s - n * t)
    P[..., 1, 1] = 1
    P[..., 1, 3] = -2 * (1 - c) / n
    P[..., 1, 4] = (4 * s - 3 * n * t) / n
    P[..., 2, 2] = c
    P[..., 2, 5] = s / n
    P[..., 3, 0] = 3 * n * s
    P[..., 3, 3] = c
    P[..., 3, 4] = 2 * s
    P[..., 4, 0] = -6 * n * (1 - c)
    P[..., 4, 3] = -2 * s
    P[..., 4, 4] = 4 * c - 3
    P[..., 5, 2] = -n * s
    P[..., 5, 5] = c
    return P


def hcw_discrete(n, Ts):
    """Exact zero-order-hold discretisation x+ = Ad x + Bd u."""
    A, B = hcw_matrices(n)
    M = np.zeros((9, 9))
    M[:6, :6] = A
    M[:6, 6:] = B
    E = expm(M * Ts)
    return E[:6, :6], E[:6, 6:]


def pro_state(n, t, rho, alpha, y0, zeta, beta):
    """Bounded (drift-free) HCW relative orbit ("passive relative orbit")."""
    th, ph = n * t + alpha, n * t + beta
    return np.stack([rho * np.cos(th), y0 - 2 * rho * np.sin(th), zeta * np.sin(ph),
                     -rho * n * np.sin(th), -2 * rho * n * np.cos(th),
                     zeta * n * np.cos(ph)], axis=-1)


def rtn_basis(r, v):
    """Rows are the R, T, N unit vectors of the orbit frame defined by (r, v)."""
    R = r / np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h, axis=-1, keepdims=True)
    T = np.cross(N, R)
    return np.stack([R, T, N], axis=-2)


def eci_to_lvlh(rc, vc, r, v):
    """Relative state of (r, v) w.r.t. chief (rc, vc) in the rotating RTN frame of the chief."""
    Q = rtn_basis(rc, vc)
    w = np.array([0.0, 0.0, np.linalg.norm(np.cross(rc, vc)) / np.dot(rc, rc)])
    rho = (r - rc) @ Q.T
    rhod = (v - vc) @ Q.T - np.cross(w, rho)
    return np.concatenate([rho, rhod], axis=-1)


def lvlh_to_eci(rc, vc, x):
    Q = rtn_basis(rc, vc)
    w = np.array([0.0, 0.0, np.linalg.norm(np.cross(rc, vc)) / np.dot(rc, rc)])
    rho, rhod = x[..., :3], x[..., 3:]
    r = rc + rho @ Q
    v = vc + (rhod + np.cross(w, rho)) @ Q
    return r, v


def kep_to_cart(a, e, inc, raan, argp, nu, mu=3.986004418e14):
    p = a * (1 - e * e)
    r = p / (1 + e * np.cos(nu))
    rp = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    vp = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    cO, sO, ci, si, cw, sw = (np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc),
                              np.cos(argp), np.sin(argp))
    Rm = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                   [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                   [sw * si, cw * si, ci]])
    return Rm @ rp, Rm @ vp
