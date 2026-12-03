"""Closed-loop simulation of one real conjunction event and metric extraction."""
import numpy as np
from .constants import DAY
from .conjunction import pc_foster
from .spacecraft import NavFilter
from .control import SwarmController


def swarm_pc(pcs):
    return 1.0 - np.prod(1.0 - np.asarray(pcs))


def run_event(ev, plant, ctrl_cfg, bus, rng, record=0):
    """Run the closed loop.  record = k-stride for trajectory logging (0 = no logging)."""
    N, Ts, K, k_tca = plant.N, plant.Ts, plant.K, plant.k_tca
    R_hb = 0.5 * (bus.span + ev.c_span)
    ctrl = SwarmController(plant.n, N, Ts, bus, ctrl_cfg, plant.g[0][:, :3], R_hb,
                           horizon_s=k_tca * Ts + 60.0)
    nav = NavFilter(bus, N, Ts, plant.n, rng, ideal=plant.cfg.ideal_nav)
    dv_cmd = np.zeros((N, 3))
    dv_pre, dv_post = np.zeros(N), np.zeros(N)
    dmin = np.inf
    err_max_post, t_reform = 0.0, np.nan
    k_last_bad = k_tca
    err_pre_max = 0.0
    H_min, h_last, armed_last = np.inf, np.full(N, np.nan), False
    u_sat_steps = 0
    h_pair_min = np.inf
    armed_steps, active_steps = 0, 0
    log = dict(t=[], x=[], g=[], u=[], H=[], h=[], armed=[], dmin=[], err=[], V=[], Vr=[], ret=[], hp=[], act=[]) if record else None
    Hmat = np.kron(ctrl.H, ctrl.P)
    Hmat_r = np.kron(np.eye(N), ctrl.P_ret)
    for k in range(K):
        tau = (k_tca - k) * Ts
        cdm = ev.latest(tau) if tau > 0 else None
        xhat = plant.g[k] + nav.update(plant.x - plant.g[k], dv_cmd)
        u, info = ctrl.filter(k, tau, xhat, plant.g[k], plant.g_tca, cdm)
        # true (not estimated) diagnostics
        p = plant.x[:, :3]
        D = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2) + np.eye(N) * 1e9
        dk = D.min()
        dmin = min(dmin, dk)
        e_true = plant.x - plant.g[k]
        en = np.linalg.norm(e_true[:, :3], axis=1)
        if record and k % record == 0:
            log['t'].append(k * Ts)
            log['x'].append(plant.x.copy())
            log['g'].append(plant.g[k].copy())
            log['u'].append(u.copy())
            log['H'].append(info['H'].copy())
            log['h'].append(info['h'].copy())
            log['armed'].append(info['armed'])
            log['dmin'].append(dk)
            log['err'].append(en.copy())
            ev_ = e_true.ravel()
            log['V'].append(float(ev_ @ Hmat @ ev_))
            log['Vr'].append(float(ev_ @ Hmat_r @ ev_))
            log['ret'].append(ctrl.ret.copy())
            log['hp'].append(info.get('h_pair_min', np.nan))
            log['act'].append(info['active'])
        dv, dv_cmd = plant.step(k, u)
        if k < k_tca:
            dv_pre += dv
            err_pre_max = max(err_pre_max, en.max())
        else:
            dv_post += dv
            err_max_post = max(err_max_post, en.max())
            if en.max() > 20.0:
                k_last_bad = k
        armed_steps += int(info['armed'])
        if info['armed'] and not info.get('coast', False):
            H_min = min(H_min, float(np.nanmin(info['H'])))
            h_last = info['h'].copy()
        if 0 < tau:
            armed_last = bool(info['armed']) if tau > ctrl_cfg.tau_min else armed_last
        u_sat_steps += int(np.any(np.abs(u) >= 0.999 * bus.a_max))
        active_steps += int(info['active'])
        if 'h_pair_min' in info:
            h_pair_min = min(h_pair_min, info['h_pair_min'])
    # ---------------- outcome against the final (best-knowledge) CDM
    fin = ev.final
    miss_sat, miss_slot = plant.miss_rtn(fin.rho)
    E, C2 = fin.E, fin.C2
    pc_sat = np.atleast_1d(pc_foster(miss_sat @ E.T, C2, R_hb))
    pc_slot = np.atleast_1d(pc_foster(miss_slot @ E.T, C2, R_hb))
    e_end = plant.x - plant.g[K]
    # property-1 check: Pc with respect to the last CDM the controller could act on (tau > tau_min)
    lc = ev.latest(ctrl_cfg.tau_min + Ts)
    pc_known = np.full(N, np.nan)
    if lc is not None:
        ms, _ = plant.miss_rtn(lc.rho, lc.w)
        pc_known = np.atleast_1d(pc_foster(ms @ lc.E.T, lc.C2, R_hb))
    out = dict(event_id=ev.event_id, mission=ev.mission_id, mode=ctrl_cfg.mode, plant=plant.kind,
               pc_sat=pc_sat, pc_slot=pc_slot, pc_swarm=swarm_pc(pc_sat), pc_swarm_slot=swarm_pc(pc_slot),
               miss_sat=np.linalg.norm(miss_sat @ E.T, axis=1), miss_slot=np.linalg.norm(miss_slot @ E.T, axis=1),
               dv_pre=dv_pre, dv_post=dv_post, dv_total=dv_pre + dv_post, dmin=dmin,
               h_pair_min=h_pair_min, err_end=np.linalg.norm(e_end[:, :3], axis=1),
               t_reform_h=(k_last_bad - k_tca) * Ts / 3600.0, reformed=bool(k_last_bad < K - 360),
               err_pre_max=err_pre_max, pc_known=pc_known, H_min=H_min, h_last=h_last, armed_last=armed_last,
               u_sat_steps=u_sat_steps, ret_switches=ctrl.ret_switches, qp_fail=ctrl.qp_fail, final_tau_h=fin.tau / 3600.0,
               known_tau_h=(lc.tau / 3600.0 if lc is not None else np.nan), pc_alert_cdm=float(getattr(ctrl, 'pc_alert', np.nan)),
               armed_ever=ctrl.arm_tau is not None, arm_tau_h=(ctrl.arm_tau or np.nan) / 3600.0,
               armed_steps=armed_steps, active_steps=active_steps, qp_solves=ctrl.qp_solves,
               slack_d=ctrl.slack_d_max, slack_s=ctrl.slack_s_max, n_plans=ctrl.n_plans,
               infeasible_plan=ctrl.infeasible_plan, pulses=plant.mod.pulses.copy(),
               prop_used=bus.mass - plant.mod.mass, k_tca=k_tca, Ts=Ts,
               z_sat=miss_sat @ E.T, z_slot=miss_slot @ E.T, g_tca=plant.g_tca.copy(), n=plant.n, R_hb=R_hb)
    if record:
        for key in log:
            log[key] = np.array(log[key])
        out['log'] = log
    return out


def screen_event(ev, form_tca_pos_fn, bus, p_alert, tau_min, tau_max=2 * DAY):
    """Cheap pre-screen: would the unmanoeuvred swarm ever raise an alert on this event?
    form_tca_pos_fn(ev) -> (N,3) slot positions at TCA (HCW)."""
    R_hb = 0.5 * (bus.span + ev.c_span)
    g = form_tca_pos_fn(ev)
    best = 0.0
    for c in ev.cdms:
        if c.tau < tau_min or c.tau > tau_max:
            continue
        z = (c.rho[None, :] - g) @ c.E.T
        best = max(best, float(np.max(pc_foster(z, c.C2, R_hb))))
    return best
