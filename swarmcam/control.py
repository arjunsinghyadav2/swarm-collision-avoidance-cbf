"""Swarm controller: cooperative goal tracking + control-barrier-function safety filter.

  nominal   u_nom = -c K sum_j [(L + B)]_ij e_j      (consensus-coupled LQR formation tracking)
  filter    u = argmin sum ||u_i-u_nom,i||^2 + w sum_(i,j) ||(u_i-u_nom,i)-(u_j-u_nom,j)||^2
            s.t.  debris "reserve-augmented zero-effort-miss" barriers   (this work)
                  pairwise braking-distance barriers  (Borrmann et al. 2015; Wang et al. 2017)
                  thrust box bounds
The QP is solved with OSQP (Stellato et al. 2020).
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_continuous_are
import osqp
from .relmotion import hcw_matrices, hcw_stm
from .conjunction import whitener, pc_foster, kappa_for_pc


@dataclass
class CtrlConfig:
    mode: str = 'rigid'          # 'none' | 'independent' | 'rigid'
    pairwise: bool = True
    # debris barrier
    p_alert: float = 1e-4        # arm when any member exceeds this collision probability
    p_target: float = 1e-6       # barrier guarantees Pc <= p_target for every member
    d_min: float = 100.0         # additional Euclidean miss-distance floor [m]
    kappa_margin: float = 0.3    # extra Mahalanobis margin for navigation / model error
    eta: float = 0.7             # efficiency threshold: burn only where |g| >= eta * max|g|
    ud_frac: float = 0.25        # fraction of a_max reserved for debris avoidance
    tau_min: float = 900.0       # no avoidance burns later than this before TCA [s]
    tau_arm_max: float = 86400.0 # earliest lead time at which the barrier may be armed [s]
    verbose: bool = False
    need_margin: float = 0.05    # planner over-provisions the reserve by this fraction ...
    need_abs: float = 0.05       # ... plus this many sigma (actuator / navigation robustness)
    gamma_d: float = 0.05        # class-K gain of the debris barrier [1/s]
    n_dir: int = 72              # candidate half-space normals
    # pairwise barrier
    Ds: float = 30.0             # safety distance [m]
    gamma_s: float = 0.02        # [1/s]
    brake_frac: float = 0.4      # fraction of a_max assumed for braking, per satellite (0.25 until hill-climb stage G)
    neighbor_range: float = 800.0
    w_lap: float = 0.0           # Laplacian weight on differential corrections
    # nominal controller
    q_pos: float = 1.0 / 200.0 ** 2
    q_vel: float = 400.0         # = 1 / (0.05 m/s)^2  (hill-climb stage D)
    r_u: float = 2.5e11          # = 1 / (2e-6 m/s^2)^2  (hill-climb, tune_nominal.py)
    c_gain: float = 1.0
    a_couple: float = 0.0        # consensus edge weight (0 = pinned only)
    nom_frac: float = 0.5        # nominal command clipped to this fraction of a_max
    hold_return: bool = True     # while armed: keep formation shape only, do not pull back to slots
    hold_selective: bool = False # independent mode: suspend slot tracking only for satellites that must dodge
    hold_margin: float = 0.5     # a slot closer than this [sigma] to its keep-out boundary counts as unsafe
    disarm_on_clear: bool = False  # True: drop the barrier as soon as a later CDM clears the alert. Rejected in
                                 # hill-climb stage F: the unprotected return to the slot can cross the debris
                                 # path (real event 1217). Default: stay armed, re-plan on every CDM, until TCA.
    r_u_ret: float = 2.5e12      # control weight of the low-gain 'return' LQR (0 = same as r_u)
    ret_on: float = 150.0        # switch to the return gain above this position error [m]
    ret_off: float = 40.0        # switch back to the station-keeping gain below this error [m]


def lqr_gain(n, q_pos, q_vel, r_u):
    A, B = hcw_matrices(n)
    Q = np.diag([q_pos] * 3 + [q_vel] * 3)
    R = r_u * np.eye(3)
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P), P, Q, R


def knn_graph(pos, k=3):
    """Symmetric k-nearest-neighbour adjacency on the goal geometry."""
    N = len(pos)
    D = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    Adj = np.zeros((N, N))
    for i in range(N):
        for j in np.argsort(D[i])[1:k + 1]:
            Adj[i, j] = Adj[j, i] = 1.0
    return Adj


class SwarmController:
    def __init__(self, n, N, Ts, bus, cfg, g0_pos, R_hb, horizon_s):
        self.n, self.N, self.Ts, self.bus, self.cfg, self.R_hb = n, N, Ts, bus, cfg, R_hb
        self.a_max = bus.a_max
        self.K, self.P, self.Q, self.R = lqr_gain(n, cfg.q_pos, cfg.q_vel, cfg.r_u)
        self.K_ret, self.P_ret = (lqr_gain(n, cfg.q_pos, cfg.q_vel, cfg.r_u_ret)[:2] if cfg.r_u_ret > 0
                                  else (self.K, self.P))
        self.ret = np.zeros(N, bool)
        self.b_hold = np.ones(N, bool)
        self.ret_switches = 0
        self.Adj = knn_graph(g0_pos)
        self.Lap = np.diag(self.Adj.sum(1)) - self.Adj
        self.H = cfg.a_couple * self.Lap + np.eye(N)            # L + B (all agents pinned)
        self.A, self.B = hcw_matrices(n)
        self.A21, self.A22 = self.A[3:, :3], self.A[3:, 3:]
        # tau grid for the debris barrier
        self.dtg = 3 * Ts
        self.tgrid = np.arange(0.0, horizon_s + self.dtg, self.dtg)
        Phi = hcw_stm(n, self.tgrid)
        self.Prv = Phi[:, :3, 3:]
        self.kmin = int(np.ceil(cfg.tau_min / self.dtg))
        ang = np.linspace(0, 2 * np.pi, cfg.n_dir, endpoint=False)
        self.nus = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.ud = cfg.ud_frac * self.a_max
        # debris-barrier state
        self.cdm = None
        self.armed = False
        self.n_plans = 0
        self.qp_solves = 0
        self.slack_s_max = 0.0
        self.slack_d_max = 0.0
        self.arm_tau = None
        self.infeasible_plan = False
        self.qp_fail = 0
        self._pairs = np.triu_indices(N, 1)

    # ------------------------------------------------------------------ nominal
    def nominal(self, e, track=True):
        u = -self.cfg.c_gain * (self.H @ e) @ self.K.T
        if track and self.cfg.r_u_ret > 0:
            # gain scheduling with hysteresis: far from the slot use the fuel-efficient return gain
            en = np.linalg.norm(e[:, :3], axis=1)
            new = np.where(en > self.cfg.ret_on, True, np.where(en < self.cfg.ret_off, False, self.ret))
            self.ret_switches += int(np.sum(new != self.ret))
            self.ret = new
            u = np.where(self.ret[:, None], -self.cfg.c_gain * e @ self.K_ret.T, u)
        lim = self.cfg.nom_frac * self.a_max
        return np.clip(u, -lim, lim)

    # ------------------------------------------------------------------ debris barrier
    def _set_cdm(self, cdm):
        self.cdm = cdm
        E = cdm.E
        W, smin, sdet = whitener(cdm.C2)
        self.M = W @ E                                             # whitened B-plane projector (2x3)
        self.E, self.C2 = E, cdm.C2
        cfg = self.cfg
        # Mahalanobis keep-out for the Pc target; the Euclidean floor d_min is direction dependent:
        # the half-space {nu.zeta >= kappa} is at physical distance kappa / |W nu| from the debris.
        self.kappa_pc = kappa_for_pc(cfg.p_target, self.R_hb, smin, sdet)
        self.kappa_p = np.maximum(self.kappa_pc, cfg.d_min * np.linalg.norm(self.nus @ W, axis=1)) \
            + cfg.kappa_margin                                     # (P,)
        self.Gt = -np.einsum('ij,kjl->kil', self.M, self.Prv)      # d zeta / d(impulse), (K,2,3)
        self.gn = None

    def _zeta(self, tau, e, g_tca):
        Phi_r = hcw_stm(self.n, tau)[:3, :]
        r_tca = g_tca[:, :3] + e @ Phi_r.T
        return (self.cdm.rho[None, :] - r_tca) @ self.M.T, r_tca

    def _plan(self, zeta, k_now):
        """Choose half-space normal(s) nu and efficiency threshold(s) lambda."""
        cfg, N = self.cfg, self.N
        if self.gn is None:
            gv = np.einsum('kij,pi->pkj', self.Gt, self.nus)        # (P,K,3)
            self.gv_all = gv
            self.gn = np.linalg.norm(gv, axis=2)                    # (P,K)
        k0, k1 = self.kmin, min(k_now, self.gn.shape[1] - 1)
        marg_all = zeta @ self.nus.T - self.kappa_p[None, :]        # (N,P)
        need_all = np.maximum(-marg_all, 0.0)
        if cfg.mode == 'rigid':
            groups = [(np.arange(N), need_all.max(axis=0), marg_all.min(axis=0))]
        else:
            groups = [(np.array([i]), need_all[i], marg_all[i]) for i in range(N)]
        Kt = self.gn.shape[1]
        self.b_gvec = np.zeros((N, Kt, 3))
        self.b_R = np.zeros((N, Kt))
        self.b_rate = np.zeros((N, Kt))
        self.b_nu = np.zeros((N, 2))
        self.b_kappa = np.zeros(N)
        self.b_dvpred = np.zeros(N)
        self.infeasible_plan = False
        if k1 <= k0:
            return
        for idx, need, marg in groups:
            best = None
            for p in range(len(self.nus)):
                g = self.gn[p, k0:k1 + 1]
                nd = need[p] * (1.0 + cfg.need_margin) + cfg.need_abs
                if need[p] <= 0.0:
                    cand = (-1e-9 * marg[p], p, g.max() * cfg.eta, True)
                else:
                    lam = cfg.eta * g.max()
                    tot = self.ud * self.dtg * g[g >= lam].sum()
                    feas = True
                    if tot < nd:
                        gs = np.sort(g)[::-1]
                        cs = self.ud * self.dtg * np.cumsum(gs)
                        j = np.searchsorted(cs, nd)
                        if j >= len(gs):
                            lam, feas = 0.0, False
                        else:
                            lam = gs[j]
                    mask = g >= lam
                    cs2 = self.ud * self.dtg * np.cumsum(g * mask)
                    j = min(np.searchsorted(cs2, nd), len(g) - 1)
                    dv = self.ud * self.dtg * np.count_nonzero(mask[:j + 1])
                    cand = (dv if feas else 1e6 + need[p] / max(cs2[-1], 1e-12), p, lam, feas)
                if best is None or cand[0] < best[0]:
                    best = cand
            dv, p, lam, feas = best
            if cfg.verbose:
                print(f'   plan sats {idx[0]}..{idx[-1]} tau {k_now * self.dtg / 3600:5.1f} h  dir {p:3d} need {need[p]:6.2f} sig '
                      f'kappa {self.kappa_p[p]:5.2f} (pc {self.kappa_pc:4.2f}) eff_max {self.gn[p, k0:k1 + 1].max():8.2f} lam {lam:8.2f} '
                      f'dv_pred {1e3 * max(dv, 0):7.1f} mm/s feas {feas}')
            if not feas:
                self.infeasible_plan = True
            gfull = self.gn[p]
            mask = np.zeros(Kt, bool)
            mask[k0:] = gfull[k0:] >= lam
            rate = self.ud * gfull * mask
            Rcum = self.dtg * np.cumsum(rate)
            for i in idx:
                self.b_gvec[i] = self.gv_all[p]
                self.b_R[i], self.b_rate[i], self.b_nu[i] = Rcum, rate, self.nus[p]
                self.b_kappa[i] = self.kappa_p[p]
                self.b_dvpred[i] = dv
        self.n_plans += 1

    def _reserve(self, tau):
        kf = tau / self.dtg
        k0 = min(int(np.floor(kf)), self.b_R.shape[1] - 1)
        k1 = min(k0 + 1, self.b_R.shape[1] - 1)
        f = kf - k0
        return (1.0 - f) * self.b_R[:, k0] + f * self.b_R[:, k1]

    def _update_debris(self, tau, cdm, e, g_tca):
        """Arming / re-planning logic; runs when a new CDM arrives."""
        cfg = self.cfg
        self._set_cdm(cdm)
        k_now = int(round(tau / self.dtg))
        zeta, r_tca = self._zeta(tau, e, g_tca)
        z = (cdm.rho[None, :] - r_tca) @ self.E.T
        pc_now = pc_foster(z, self.C2, self.R_hb)
        z_slot = (cdm.rho[None, :] - g_tca[:, :3]) @ self.E.T
        pc_slot = pc_foster(z_slot, self.C2, self.R_hb)
        self.pc_pred = np.atleast_1d(pc_now)
        if cfg.verbose:
            print(f'CDM tau {tau / 3600:5.1f} h: maxPc now {np.max(pc_now):.1e} slots {np.max(pc_slot):.1e} '
                  f'sig {np.sqrt(np.linalg.eigvalsh(self.C2)).round(0)} armed {self.armed}')
        if (not self.armed and np.max(pc_now) >= cfg.p_alert and cfg.tau_min < tau <= cfg.tau_arm_max):
            self.armed = True
            self.arm_tau = tau
        elif (cfg.disarm_on_clear and self.armed and np.max(pc_slot) < cfg.p_target
              and np.max(pc_now) < cfg.p_target):
            self.armed = False                       # alert cleared by better tracking data
        if self.armed:
            self._plan(zeta, k_now)
            # satellites whose own goal slot violates their keep-out half-space must leave it ("dodgers")
            zs = (cdm.rho[None, :] - g_tca[:, :3]) @ self.M.T
            self.b_hold = (np.sum(self.b_nu * zs, axis=1) - self.b_kappa) < cfg.hold_margin

    # ------------------------------------------------------------------ safety filter
    def filter(self, k, tau, xhat, g_k, g_tca, cdm):
        """Returns the filtered command (N,3) and a diagnostics dict."""
        cfg, N = self.cfg, self.N
        e = xhat - g_k
        u_nom = self.nominal(e)
        info = dict(armed=False, H=np.full(N, np.nan), h=np.full(N, np.nan), active=False)
        d_rows = s_rows = None
        viol = False
        if cfg.mode != 'none':
            if tau <= 0 and self.armed:
                self.armed = False
            if tau > 0 and cdm is not None and cdm is not self.cdm:
                self._update_debris(tau, cdm, e, g_tca)
            if self.armed and tau > cfg.tau_min:
                # reserve R(tau): piecewise linear between grid knots; the sampled-data constraint uses
                # the exact reserve decrement over the coming control period (zero-order hold)
                R_now, R_next = self._reserve(tau), self._reserve(max(tau - self.Ts, 0.0))
                kk = min(int(round((tau - 0.5 * self.Ts) / self.dtg)), self.b_R.shape[1] - 1)
                zeta, _ = self._zeta(tau, e, g_tca)
                h = np.sum(self.b_nu * zeta, axis=1) - self.b_kappa
                Hb = h + R_now
                if cfg.mode == 'rigid':
                    Hb = np.full(N, Hb.min())
                info.update(armed=True, H=Hb, h=h)
                if cfg.hold_return:
                    # LQR pull-back towards the slots would fight the barrier in the directions the
                    # barrier does not constrain (wasted fuel): track the displaced formation instead
                    if cfg.mode == 'rigid':
                        u_nom = self.nominal(e - e.mean(axis=0, keepdims=True), track=False)
                    elif cfg.hold_selective:
                        # only the dodgers stop tracking; the others keep station on their (safe) slots
                        u_nom = np.where(self.b_hold[:, None], 0.0, u_nom)
                    else:
                        u_nom = np.zeros_like(u_nom)
                gv = self.b_gvec[:, kk, :]                             # (N,3)
                rhs = (R_now - R_next) / self.Ts - cfg.gamma_d * Hb
                d_rows = (gv, rhs)
                viol = viol or bool(np.any(np.sum(gv * u_nom, axis=1) < rhs))
            elif self.armed and tau > 0:
                # inside tau_min: coast through the encounter (zero-effort miss is then invariant)
                zeta, _ = self._zeta(tau, e, g_tca)
                h = np.sum(self.b_nu * zeta, axis=1) - self.b_kappa
                info.update(armed=True, H=h.copy(), h=h, coast=True)
                u_nom = np.zeros_like(u_nom)
        if cfg.pairwise:
            iu, ju = self._pairs
            p, v = xhat[:, :3], xhat[:, 3:]
            dp, dv = p[iu] - p[ju], v[iu] - v[ju]
            d = np.linalg.norm(dp, axis=1)
            near = d < cfg.neighbor_range
            da = 2 * cfg.brake_frac * self.a_max
            ph = dp / d[:, None]
            rad = np.sqrt(2 * da * np.maximum(d - cfg.Ds, 1e-3))
            cl = np.sum(ph * dv, axis=1)
            hij = rad + cl
            drift = dp @ self.A21.T + dv @ self.A22.T
            lfh = da * cl / rad + (np.sum(dv * dv, axis=1) - cl ** 2) / d + np.sum(ph * drift, axis=1)
            rhs = -cfg.gamma_s * hij - lfh
            info['h_pair_min'] = float(hij[near].min()) if near.any() else np.inf
            if near.any():
                s_rows = (iu[near], ju[near], ph[near], rhs[near])
                val = np.sum(ph[near] * (u_nom[iu[near]] - u_nom[ju[near]]), axis=1)
                viol = viol or bool(np.any(val < rhs[near]))
        u = u_nom
        if viol:
            u = self._solve_qp(u_nom, d_rows, s_rows)
            info['active'] = True
        info['u_nom'] = u_nom
        return u, info

    def _solve_qp(self, u_nom, d_rows, s_rows):
        N, am = self.N, self.a_max
        nd = N if d_rows is not None else 0
        ns = len(s_rows[0]) if s_rows is not None else 0
        nv = 3 * N
        nvar = nv + nd + ns
        m = nd + ns
        Pm = 2.0 * np.kron(np.eye(N) + self.cfg.w_lap * self.Lap, np.eye(3))
        rho_d, rho_s = 1e4, 1e6
        Pfull = sp.block_diag([sp.csc_matrix(Pm), 2 * rho_d * sp.eye(nd), 2 * rho_s * sp.eye(ns)],
                              format='csc')
        A = np.zeros((m + nvar, nvar))
        lo = np.zeros(m + nvar)
        hi = np.full(m + nvar, np.inf)
        if nd:
            gv, rhs = d_rows
            sc = np.linalg.norm(gv, axis=1) * am + 1e-30
            for i in range(N):
                A[i, 3 * i:3 * i + 3] = gv[i] * am / sc[i]
                A[i, nv + i] = 1.0
            lo[:nd] = (rhs - np.sum(gv * u_nom, axis=1)) / sc
        if ns:
            iu, ju, ph, rhs = s_rows
            for r in range(ns):
                A[nd + r, 3 * iu[r]:3 * iu[r] + 3] = ph[r]
                A[nd + r, 3 * ju[r]:3 * ju[r] + 3] = -ph[r]
                A[nd + r, nv + nd + r] = 1.0
            lo[nd:m] = (rhs - np.sum(ph * (u_nom[iu] - u_nom[ju]), axis=1)) / am
        A[m:, :] = np.eye(nvar)
        un = (u_nom / am).ravel()
        lo[m:m + nv], hi[m:m + nv] = -1.0 - un, 1.0 - un
        lo[m + nv:] = 0.0
        prob = osqp.OSQP()
        prob.setup(Pfull, np.zeros(nvar), sp.csc_matrix(A), lo, hi, verbose=False, eps_abs=1e-7,
                   eps_rel=1e-7, max_iter=4000, polish=True)
        res = prob.solve()
        self.qp_solves += 1
        if res.x is None or not np.all(np.isfinite(res.x)):
            self.qp_fail += 1
            return u_nom
        x = res.x
        if nd:
            self.slack_d_max = max(self.slack_d_max, float(np.max(x[nv:nv + nd])))
        if ns:
            self.slack_s_max = max(self.slack_s_max, float(np.max(x[nv + nd:])))
        return np.clip(u_nom + am * x[:nv].reshape(N, 3), -am, am)
