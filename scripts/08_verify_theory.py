"""Numerical sanity checks of the analytical results used in the report (not proofs - the proofs are
in the report; these checks guard against algebra / sign / implementation errors).

  L1  Pc upper bound            Pc <= R^2 / (2 sqrt(det C)) * exp(-(d_M - R/sigma_min)^2 / 2)
  L2  zero-effort-miss          d/dt [Phi(tau) e] = Phi(tau) B u   (invariant when u = 0)
  T2  Lyapunov decrease         V = e'((L+B) x P) e,  Vdot <= -e'((L+B) x Q) e  for c >= 1/(2 lambda_min)
  P3  pairwise barrier          analytic L_f h + L_g h u  vs finite differences along the HCW flow
"""
import sys, pickle
import numpy as np
from scipy.linalg import expm, eigvalsh
sys.path.insert(0, '.')
from swarmcam.conjunction import pc_foster, whitener, kappa_for_pc
from swarmcam.relmotion import hcw_matrices, hcw_stm
from swarmcam.control import lqr_gain, knn_graph, CtrlConfig
from swarmcam.plant import ring_formation, slots_lvlh

rng = np.random.default_rng(1)
out = {}

# ---------------------------------------------------------------- L1 on the real CDM covariances
evs = pickle.load(open('data/kelvins/events_selected.pkl', 'rb'))
worst, n_chk, tight = -np.inf, 0, []
for e in evs:
    R = 0.5 * (2.6 + e.c_span)
    for c in e.cdms:
        W, smin, sdet = whitener(c.C2)
        for _ in range(20):
            dM = R / smin + rng.uniform(0.0, 6.0)
            th = rng.uniform(0, 2 * np.pi)
            zeta = dM * np.array([np.cos(th), np.sin(th)])
            m = np.linalg.solve(W, zeta)                       # physical miss vector with |W m| = dM
            pc = float(pc_foster(m, c.C2, R))
            bound = R ** 2 / (2 * sdet) * np.exp(-0.5 * (dM - R / smin) ** 2)
            if pc > 1e-300:
                worst = max(worst, np.log10(pc) - np.log10(bound))
                tight.append(np.log10(bound) - np.log10(pc))
            n_chk += 1
        # kappa inversion
        k = kappa_for_pc(1e-6, R, smin, sdet)
        assert R ** 2 / (2 * sdet) * np.exp(-0.5 * (k - R / smin) ** 2) <= 1e-6 * (1 + 1e-9) or k == R / smin
print(f'L1: {n_chk} samples on real CDM covariances; max log10(Pc/bound) = {worst:.3f} (must be <= 0); '
      f'median conservatism {np.median(tight):.2f} decades')
out['L1'] = dict(n=n_chk, worst=worst, tight=np.array(tight))
assert worst <= 1e-6

# ---------------------------------------------------------------- L2
n = 1.1e-3
A, B = hcw_matrices(n)
err_stm = max(np.abs(hcw_stm(n, t) - expm(A * t)).max() / np.abs(expm(A * t)).max() for t in (10.0, 900.0, 5000.0, 40000.0))
e0 = rng.normal(0, 1, 6) * np.array([50, 50, 50, 0.05, 0.05, 0.05])
tc, dt = 20000.0, 1.0
e, zem, lhs, rhs = e0.copy(), [], [], []
for k in range(4000):
    t = k * dt
    u = 1e-3 * np.array([np.sin(1e-3 * t), np.cos(2e-3 * t), 0.5]) if 1000 <= k < 2000 else np.zeros(3)
    z0 = hcw_stm(n, tc - t)[:3] @ e
    e = expm(A * dt) @ e + np.linalg.solve(A + 1e-12 * np.eye(6), (expm(A * dt) - np.eye(6))) @ B @ u if False else \
        hcw_stm(n, dt) @ e + (hcw_stm(n, dt / 2) @ B @ u) * dt
    z1 = hcw_stm(n, tc - t - dt)[:3] @ e
    zem.append(z1)
    lhs.append((z1 - z0) / dt)
    rhs.append(hcw_stm(n, tc - t - dt / 2)[:3, 3:] @ u)
zem, lhs, rhs = map(np.array, (zem, lhs, rhs))
drift_free = np.abs(zem[:1000] - zem[0]).max()
sens_err = np.abs(lhs - rhs).max() / np.abs(rhs).max()
print(f'L2: closed-form STM vs expm rel. err {err_stm:.1e}; ZEM drift over 1000 s coast {drift_free:.2e} m; '
      f'd(ZEM)/dt vs Phi_rv u rel. err {sens_err:.1e}')
out['L2'] = dict(err_stm=err_stm, drift_free=drift_free, sens_err=sens_err)
assert drift_free < 1e-6 and sens_err < 1e-3

# ---------------------------------------------------------------- T2
cfg = CtrlConfig()
form = ring_formation()
g0 = slots_lvlh(form, n, 0.0)[:, :3]
N = len(g0)
Lap = np.diag(knn_graph(g0).sum(1)) - knn_graph(g0)
rows = []
for a_c, c in ((0.0, 1.0), (0.5, 1.0), (2.0, 0.5), (2.0, 0.3), (2.0, 0.1)):
    for r_u in (cfg.r_u, cfg.r_u_ret):
        K, P, Q, Rm = lqr_gain(n, cfg.q_pos, cfg.q_vel, r_u)
        H = a_c * Lap + np.eye(N)
        lam = eigvalsh(H)
        Acl = np.kron(np.eye(N), A) - c * np.kron(H, B @ K)
        M = np.kron(H, P)
        Vd = Acl.T @ M + M @ Acl                             # Vdot = e' Vd e
        gap = eigvalsh(Vd + np.kron(H, Q)).max()             # <= 0  <=>  Vdot <= -e'(H x Q)e
        rate = -np.linalg.eigvals(Acl).real.max()
        rows.append(dict(a=a_c, c=c, r_u=r_u, lam_min=lam[0], c_min=0.5 / lam[0], gap=gap, rate=rate,
                         bound_rate=0.5 * eigvalsh(Q).min() / eigvalsh(P).max()))
        print(f'T2: a={a_c:3.1f} c={c:3.1f} r_u={r_u:.1e}  lambda_min(L+B)={lam[0]:.2f}  c_min={0.5 / lam[0]:.2f}  '
              f'max eig(Vdot + HxQ)={gap:+.2e}  slowest closed-loop pole {-rate:.2e} 1/s '
              f'(time const {1 / rate / 3600:.2f} h)')
        if c >= 0.5 / lam[0]:
            assert gap <= 1e-9 * np.abs(eigvalsh(Vd)).max() + 1e-12
out['T2'] = rows

# ---------------------------------------------------------------- P3
a_max = 0.30 * 1.0 / 150.0
da, Ds = 2 * cfg.brake_frac * a_max, cfg.Ds


def hfun(xi, xj):
    dp, dv = xi[:3] - xj[:3], xi[3:] - xj[3:]
    d = np.linalg.norm(dp)
    return np.sqrt(2 * da * (d - Ds)) + dp @ dv / d


worst = 0.0
for _ in range(2000):
    xi = np.r_[rng.normal(0, 60, 3), rng.normal(0, 0.1, 3)]
    xj = np.r_[rng.normal(0, 60, 3), rng.normal(0, 0.1, 3)]
    if np.linalg.norm(xi[:3] - xj[:3]) < Ds + 5:
        continue
    ui, uj = rng.normal(0, 1e-3, 3), rng.normal(0, 1e-3, 3)
    dp, dv = xi[:3] - xj[:3], xi[3:] - xj[3:]
    d = np.linalg.norm(dp)
    ph = dp / d
    rad, cl = np.sqrt(2 * da * (d - Ds)), ph @ dv
    drift = A[3:, :3] @ dp + A[3:, 3:] @ dv
    ana = da * cl / rad + (dv @ dv - cl ** 2) / d + ph @ drift + ph @ (ui - uj)
    eps = 1e-3
    fi = lambda x, u: A @ x + B @ u
    num = (hfun(xi + eps * fi(xi, ui), xj + eps * fi(xj, uj)) - hfun(xi - eps * fi(xi, ui), xj - eps * fi(xj, uj))) / (2 * eps)
    worst = max(worst, abs(ana - num) / (abs(num) + 1e-6))
print(f'P3: analytic vs numerical d h_ij/dt, worst relative error {worst:.1e}')
out['P3'] = worst
assert worst < 1e-4

# feasibility bound of Proposition 3:  -L_f h_ij <= da + 2 n^2 d  on the safe set (h_ij >= 0), any relative velocity
n_max = 1.16e-3                                    # mean motion of the lowest orbit in the data set (300 km) [rad/s]
A21, A22 = np.diag([3 * n_max ** 2, 0.0, -n_max ** 2]), np.array([[0.0, 2 * n_max, 0.0], [-2 * n_max, 0.0, 0.0], [0.0, 0.0, 0.0]])
gap, m_ = -np.inf, 200000
for _ in range(m_):
    d = rng.uniform(Ds + 1e-3, cfg.neighbor_range)
    ph = rng.normal(size=3); ph /= np.linalg.norm(ph)
    cl = rng.uniform(-np.sqrt(2 * da * (d - Ds)), 2.0)              # closing speed allowed by h_ij >= 0
    tv = rng.normal(size=3); tv -= (tv @ ph) * ph; tv *= rng.uniform(0.0, 3.0) / np.linalg.norm(tv)
    dv = cl * ph + tv
    Lf = da * cl / np.sqrt(2 * da * (d - Ds)) + (dv @ dv - cl ** 2) / d + ph @ (A21 @ (d * ph) + A22 @ dv)
    gap = max(gap, -Lf - (da + 2 * n_max ** 2 * d))
need = da + 2 * n_max ** 2 * cfg.neighbor_range
print(f'P3: max of (-L_f h) - (da + 2 n^2 d) over {m_} samples: {gap:+.2e} (must be <= 0); '
      f'worst-case requirement {need:.2e} m/s^2 vs 2 a_max = {2 * a_max:.2e} m/s^2')
out['P3_gap'], out['P3_need'], out['P3_n'] = float(gap), float(need), m_
assert gap <= 1e-12 and need <= 2 * a_max
pickle.dump(out, open('results/theory_checks.pkl', 'wb'))
print('all checks passed')
