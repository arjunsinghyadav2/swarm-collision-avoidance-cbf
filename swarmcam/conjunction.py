"""Short-encounter conjunction geometry and collision probability.

Pc: 2-D Gaussian integral over the combined hard-body disk in the encounter (B-) plane
(Foster & Estes 1992), evaluated with the 1-D erf form of Alfano (2005).
"""
import numpy as np
from scipy.special import ndtr

_GLX, _GLW = np.polynomial.legendre.leggauss(96)


def cov_from_sigmas(sr, st, sn, ct_r, cn_r, cn_t):
    C = np.diag([sr * sr, st * st, sn * sn]).astype(float)
    C[0, 1] = C[1, 0] = ct_r * sr * st
    C[0, 2] = C[2, 0] = cn_r * sr * sn
    C[1, 2] = C[2, 1] = cn_t * st * sn
    return C


def chaser_rtn_in_target_rtn(v_t, w):
    """Rotation whose rows are the chaser R,T,N axes expressed in the target RTN frame.
    v_t: target orbital speed (along target T); w: chaser-minus-target velocity (target RTN).
    At TCA both objects are (to < 1e-3 rad) at the same geocentric direction, so R is shared."""
    R = np.array([1.0, 0.0, 0.0])
    vc = np.array([0.0, v_t, 0.0]) + w
    N = np.cross(R, vc)
    N /= np.linalg.norm(N)
    T = np.cross(N, R)
    return np.stack([R, T, N])


def bplane_basis(w):
    """2x3 matrix E whose rows span the plane normal to the relative velocity w."""
    ew = w / np.linalg.norm(w)
    e1 = np.array([1.0, 0.0, 0.0]) - ew[0] * ew        # radial direction projected
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([0.0, 0.0, 1.0]) - ew[2] * ew
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ew, e1)
    return np.stack([e1, e2])


def whitener(C2):
    """Symmetric W with W C2 W = I, plus (sigma_min, sqrt(det C2))."""
    lam, V = np.linalg.eigh(C2)
    lam = np.maximum(lam, 1e-12)
    W = V @ np.diag(lam ** -0.5) @ V.T
    return W, float(np.sqrt(lam.min())), float(np.sqrt(lam.prod()))


def pc_foster(z, C2, R):
    """Collision probability for B-plane miss vector(s) z (...,2), covariance C2, radius R."""
    z = np.atleast_2d(np.asarray(z, float))
    lam, V = np.linalg.eigh(C2)
    lam = np.maximum(lam, 1e-12)
    sx, sy = np.sqrt(lam)
    zp = z @ V
    xm, ym = zp[:, 0:1], np.abs(zp[:, 1:2])           # symmetry: use |ym|
    x = R * _GLX[None, :]
    half = np.sqrt(np.maximum(R * R - x * x, 0.0))
    fx = np.exp(-0.5 * ((x - xm) / sx) ** 2) / (np.sqrt(2 * np.pi) * sx)
    # ym >= 0: both tails evaluated on the negative side to avoid cancellation
    fy = ndtr((half - ym) / sy) - ndtr((-half - ym) / sy)
    return np.squeeze(R * np.sum(_GLW[None, :] * fx * fy, axis=1))


def kappa_for_pc(pc_target, R, sig_min, sqrt_det):
    """Mahalanobis keep-out radius kappa such that d_M >= kappa  =>  Pc <= pc_target.
    From Pc <= pi R^2 * max_disk N(.;0,C)  and  d_M Lipschitz with constant 1/sig_min."""
    arg = R * R / (2.0 * sqrt_det * pc_target)
    return R / sig_min + (np.sqrt(2.0 * np.log(arg)) if arg > 1.0 else 0.0)
