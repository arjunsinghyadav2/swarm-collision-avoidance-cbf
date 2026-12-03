"""Truth models ("plants") for the closed-loop simulation.

LinearPlant : exact HCW dynamics -- the model used for the proofs.
HiFiPlant   : every satellite integrated in inertial space with the full force model of
              forces.py, finite pulsed burns, mass depletion, thrust and pointing errors.

Both expose the same interface.  The swarm's goal slots are *natural* (unforced) trajectories:
in the high-fidelity plant they are virtual satellites propagated with the same force model, so
formation keeping costs no fuel in the absence of disturbances and the deviation
e_i = x_i - g_i obeys the HCW variational dynamics to first order.
"""
from dataclasses import dataclass
import numpy as np
from .constants import MU, DAY
from .relmotion import (hcw_stm, hcw_discrete, pro_state, eci_to_lvlh, lvlh_to_eci,
                        kep_to_cart, rtn_basis)
from .forces import Environment, accel
from .spacecraft import ThrusterModulator

MJD_NOMINAL = 58650.0      # 2019-06-16: epoch used for Sun/Moon/sidereal geometry (CDMs are undated)


def ring_formation(scale=1.0):
    """Eight goal slots on two concentric passive relative orbits ("double helix ring").
    Radial and cross-track motion are in quadrature (parallel relative e/i vectors,
    D'Amico & Montenbruck 2006), so every pair is passively separated in the R-N plane."""
    rho = np.array([125.0] * 4 + [250.0] * 4) * scale
    alpha = np.radians([0, 90, 180, 270, 45, 135, 225, 315])
    return dict(rho=rho, alpha=alpha, y0=np.zeros(8), zeta=2.0 * rho, beta=alpha.copy())


def slots_lvlh(form, n, t):
    return pro_state(n, t, form['rho'], form['alpha'], form['y0'], form['zeta'], form['beta'])


@dataclass
class SimConfig:
    Ts: float = 10.0
    lead_days: float = 2.0
    post_days: float = 2.0
    inj_pos: float = 5.0        # 1-sigma initial slot-injection error [m]
    inj_vel: float = 0.002      # [m/s]
    ideal_actuators: bool = False
    ideal_nav: bool = False


class LinearPlant:
    """HCW truth: x+ = Ad x + Bd u (zero-order hold)."""
    kind = 'linear'

    def __init__(self, ev, form, cfg, bus, rng):
        self.ev, self.cfg, self.bus = ev, cfg, bus
        self.n = ev.n
        self.Ts = cfg.Ts
        tau0 = min(cfg.lead_days * DAY, np.floor(ev.cdms[0].tau / cfg.Ts) * cfg.Ts)
        self.k_tca = int(round(tau0 / cfg.Ts))
        self.K = self.k_tca + int(round(cfg.post_days * DAY / cfg.Ts))
        self.N = len(form['rho'])
        t = np.arange(self.K + 1) * cfg.Ts
        self.g = np.stack([slots_lvlh(form, self.n, ti) for ti in t])          # (K+1,N,6)
        self.g_tca = self.g[self.k_tca]
        self.Ad, self.Bd = hcw_discrete(self.n, cfg.Ts)
        inj = rng.normal(0, 1, (self.N, 6)) * np.array([cfg.inj_pos] * 3 + [cfg.inj_vel] * 3)
        self.x = self.g[0] + inj
        self.mod = ThrusterModulator(bus, self.N, cfg.Ts, rng, ideal=cfg.ideal_actuators)
        self.x_tca = None

    def step(self, k, u_cmd):
        t_on, F, dv_cmd = self.mod.command(u_cmd)
        dv_vec = np.einsum('nk,nkj->nj', t_on, F) / self.mod.mass[:, None]
        imp = np.sum(np.linalg.norm(F, axis=2) * t_on, axis=1)
        self.x = self.x @ self.Ad.T + (dv_vec / self.Ts) @ self.Bd.T
        dv_abs = np.sum(np.linalg.norm(F, axis=2) * t_on, axis=1) / self.mod.mass
        self.mod.burn_mass(imp)
        if k + 1 == self.k_tca:
            self.x_tca = self.x.copy()
        return dv_abs, dv_cmd

    def miss_rtn(self, rho_d, w_d=None):
        """Miss vectors (debris minus satellite) at TCA in chief RTN, for sats and for slots."""
        return rho_d[None, :] - self.x_tca[:, :3], rho_d[None, :] - self.g_tca[:, :3]


class Reference:
    """Unmanoeuvred reference solution for one event: virtual chief + N slot satellites,
    propagated with the full force model.  Shared by all controller variants."""

    def __init__(self, ev, form, cfg, bus, opts=None):
        self.opts = dict(drag=True, srp=True, third=True, tess=True, jmax=6)
        if opts:
            self.opts.update(opts)
        Ts = cfg.Ts
        N = len(form['rho'])
        tau0 = min(cfg.lead_days * DAY, np.floor(ev.cdms[0].tau / Ts) * Ts)
        self.k_tca = int(round(tau0 / Ts))
        self.K = self.k_tca + int(round(cfg.post_days * DAY / Ts))
        self.N, self.Ts = N, Ts
        self.bc_drag = bus.cd * bus.area_drag / bus.mass
        self.bc_srp = bus.cr * bus.area_srp / bus.mass
        # chief osculating state at TCA from the CDM orbit (frozen-orbit perigee, ascending pass)
        u_lat = np.arcsin(np.clip(np.sin(ev.lat) / np.sin(ev.inc), -1.0, 1.0))
        argp = np.pi / 2
        rc, vc = kep_to_cart(ev.sma, ev.ecc, ev.inc, 0.0, argp, u_lat - argp)
        self.mjd0 = MJD_NOMINAL - tau0 / DAY
        self.env = Environment(self.mjd0, ev.f10, ev.f3m, ev.ap)
        # 1) back-propagate the chief from TCA to t = 0
        r, v = rc[None, :].copy(), vc[None, :].copy()
        bc_d, bc_s = np.array([self.bc_drag]), np.array([self.bc_srp])
        dens_every = 6
        for k in range(self.k_tca, 0, -1):
            if (self.k_tca - k) % dens_every == 0:
                self.env.update(k * Ts, r[0])
            else:
                self.env.update(k * Ts, r[0], cached=(self.env.rho0, self.env.h0, self.env.H))
            r, v = rk4(r, v, -Ts, self.env, bc_d, bc_s, None, self.opts)
        # 2) forward: chief + slots
        ang = 0.0
        n0 = np.sqrt(MU / ev.sma ** 3)
        g0 = slots_lvlh(form, n0, 0.0)
        rs, vs = lvlh_to_eci(r[0], v[0], g0)
        R = np.vstack([r, rs])
        V = np.vstack([v, vs])
        bc_d = np.full(N + 1, self.bc_drag)
        bc_s = np.full(N + 1, self.bc_srp)
        self.chief_r = np.zeros((self.K + 1, 3))
        self.chief_v = np.zeros((self.K + 1, 3))
        self.g = np.zeros((self.K + 1, N, 6))
        self.dens = np.zeros((self.K + 1, 3))
        cache = None
        for k in range(self.K + 1):
            self.chief_r[k], self.chief_v[k] = R[0], V[0]
            self.g[k] = eci_to_lvlh(R[0], V[0], R[1:], V[1:])
            if k % dens_every == 0 or cache is None:
                cache = self.env.update(k * Ts, R[0])
            else:
                self.env.update(k * Ts, R[0], cached=cache)
            self.dens[k] = cache
            if k == self.K:
                break
            Rn, Vn = rk4(R, V, Ts, self.env, bc_d, bc_s, None, self.opts)
            c = np.dot(R[0], Rn[0]) / (np.linalg.norm(R[0]) * np.linalg.norm(Rn[0]))
            ang += np.arccos(np.clip(c, -1, 1))
            R, V = Rn, Vn
        self.n = ang / (self.K * Ts)            # orbit-averaged angular rate used by the controller
        self.g_tca = self.g[self.k_tca]


def rk4(r, v, dt, env, bc_d, bc_s, a_thr_rtn, opts):
    """One RK4 step for all objects.  a_thr_rtn (M,3): thrust acceleration held constant in
    each object's own orbit (RTN) frame during the step, or None."""
    def f(rr, vv):
        a = accel(rr, vv, env, bc_d, bc_s, **opts)
        if a_thr_rtn is not None:
            Q = rtn_basis(rr, vv)
            a = a + np.einsum('mk,mkj->mj', a_thr_rtn, Q)
        return a
    k1v = f(r, v)
    k2v = f(r + 0.5 * dt * v, v + 0.5 * dt * k1v)
    k3v = f(r + 0.5 * dt * (v + 0.5 * dt * k1v), v + 0.5 * dt * k2v)
    k4v = f(r + dt * (v + 0.5 * dt * k2v), v + dt * k3v)
    rn = r + dt * v + dt * dt / 6.0 * (k1v + k2v + k3v)
    vn = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return rn, vn


class HiFiPlant:
    kind = 'hifi'

    def __init__(self, ev, ref, cfg, bus, rng, n_sub=5):
        self.ev, self.ref, self.cfg, self.bus = ev, ref, cfg, bus
        self.N, self.Ts, self.K, self.k_tca, self.n = ref.N, ref.Ts, ref.K, ref.k_tca, ref.n
        self.g, self.g_tca = ref.g, ref.g_tca
        self.env = Environment(ref.mjd0, ev.f10, ev.f3m, ev.ap, use_msis=False)
        inj = rng.normal(0, 1, (self.N, 6)) * np.array([cfg.inj_pos] * 3 + [cfg.inj_vel] * 3)
        self.x = self.g[0] + inj
        self.r, self.v = lvlh_to_eci(ref.chief_r[0], ref.chief_v[0], self.x)
        self.mod = ThrusterModulator(bus, self.N, cfg.Ts, rng, ideal=cfg.ideal_actuators)
        self.n_sub = n_sub
        self.sat_tca = None

    def step(self, k, u_cmd):
        ref, Ts = self.ref, self.Ts
        self.env.update(k * Ts, ref.chief_r[k], cached=tuple(ref.dens[k]))
        m = self.mod.mass
        bc_d = self.bus.cd * self.bus.area_drag / m
        bc_s = self.bus.cr * self.bus.area_srp / m
        t_on, F, dv_cmd = self.mod.command(u_cmd)
        imp = np.sum(np.linalg.norm(F, axis=2) * t_on, axis=1)
        if imp.max() <= 0.0:
            self.r, self.v = rk4(self.r, self.v, Ts, self.env, bc_d, bc_s, None, ref.opts)
        elif self.cfg.ideal_actuators:
            a = np.einsum('nk,nkj->nj', t_on, F) / (m[:, None] * Ts)
            self.r, self.v = rk4(self.r, self.v, Ts, self.env, bc_d, bc_s, a, ref.opts)
        else:
            # finite burn: every pulse starts at the beginning of the period and lasts t_on
            dts = Ts / self.n_sub
            for j in range(self.n_sub):
                frac = np.clip((t_on - j * dts) / dts, 0.0, 1.0)             # (N,3)
                a = np.einsum('nk,nkj->nj', frac, F) / m[:, None]
                self.r, self.v = rk4(self.r, self.v, dts, self.env, bc_d, bc_s, a, ref.opts)
        self.mod.burn_mass(imp)
        self.x = eci_to_lvlh(ref.chief_r[k + 1], ref.chief_v[k + 1], self.r, self.v)
        if k + 1 == self.k_tca:
            self.sat_tca = (self.r.copy(), self.v.copy())
        return imp / m, dv_cmd

    def miss_rtn(self, rho_d, w_d=None):
        """Closest-approach miss vectors in chief RTN at TCA (rectilinear encounter)."""
        ref = self.ref
        rc, vc = ref.chief_r[self.k_tca], ref.chief_v[self.k_tca]
        Q = rtn_basis(rc, vc)
        w_d = self.ev.final.w if w_d is None else w_d
        rd, vd = rc + rho_d @ Q, vc + w_d @ Q

        def miss(r, v):
            dr, dv = rd[None, :] - r, vd[None, :] - v
            dt = -np.sum(dr * dv, axis=1) / np.sum(dv * dv, axis=1)
            return (dr + dv * dt[:, None]) @ Q.T
        rs, vs = lvlh_to_eci(rc, vc, self.g_tca)
        return miss(*self.sat_tca), miss(rs, vs)
