"""Hill-climb log: one-factor-at-a-time sweeps of the controller design parameters on real events.

usage: 04_hillclimb.py <n_events> <plant> <stage>
Every configuration is run on the same events and seeds as the no-avoidance baseline, so that the
avoidance-attributable delta-v (controller minus baseline) is a paired difference.
Results are appended to results/hillclimb.pkl (one record per configuration).
"""
import sys, os, pickle
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, 'scripts')
from common import selected_events, run

# every stage starts from the winner of the previous one (explicit, so the log is reproducible
# independently of the current defaults in swarmcam/control.py)
BASES = {'A': dict(r_u=2.5e11, r_u_ret=0.0, ud_frac=0.5, q_vel=25.0),
         'B': dict(r_u=2.5e11, r_u_ret=2.5e12, ud_frac=0.5, q_vel=25.0),
         'C': dict(r_u=2.5e11, r_u_ret=2.5e12, ud_frac=0.25, q_vel=25.0),
         'D': dict(r_u=2.5e11, r_u_ret=2.5e12, ud_frac=0.25, q_vel=25.0),
         'E': dict(r_u=2.5e11, r_u_ret=2.5e12, ud_frac=0.25, q_vel=400.0),
         'F': dict(r_u=2.5e11, r_u_ret=2.5e12, ud_frac=0.25, q_vel=400.0, hold_selective=False)}
for _k in 'ABCD':
    BASES[_k]['hold_selective'] = False
for _k in 'ABCDE':
    BASES[_k]['disarm_on_clear'] = True      # the behaviour of the code at the time of stages A-E
NOMINAL_KEYS = ('q_pos', 'q_vel', 'r_u', 'c_gain', 'a_couple', 'nom_frac')   # these also change the baseline

STAGES = {
    # stage A: return law after the encounter
    'A': [('A0 base (LQR return, 1 d)', 'independent', {}, dict(post_days=1.0)),
          ('A1 post 2 d', 'independent', {}, dict(post_days=2.0)),
          ('A2 return gain r_u x10, 2 d', 'independent', dict(r_u_ret=2.5e12), dict(post_days=2.0)),
          ('A3 return gain r_u x100, 2 d', 'independent', dict(r_u_ret=2.5e13), dict(post_days=2.0)),
          ('A4 return gain r_u x1000, 2 d', 'independent', dict(r_u_ret=2.5e14), dict(post_days=2.0))],
    # stage B: barrier / planner parameters
    'B': [('B0 base', 'independent', {}, {}),
          ('B1 eta 0.5', 'independent', dict(eta=0.5), {}),
          ('B2 eta 0.9', 'independent', dict(eta=0.9), {}),
          ('B3 arm <= 12 h', 'independent', dict(tau_arm_max=43200.0), {}),
          ('B4 arm <= 48 h', 'independent', dict(tau_arm_max=172800.0), {}),
          ('B5 p_target 1e-5', 'independent', dict(p_target=1e-5), {}),
          ('B6 p_target 1e-7', 'independent', dict(p_target=1e-7), {}),
          ('B7 gamma_d 0.01', 'independent', dict(gamma_d=0.01), {}),
          ('B8 ud_frac 0.25', 'independent', dict(ud_frac=0.25), {}),
          ('B9 no slot hold', 'independent', dict(hold_return=False), {})],
    # stage C: cooperation structure
    'C': [('C0 independent + pairwise CBF', 'independent', {}, {}),
          ('C1 independent, no pairwise CBF', 'independent', dict(pairwise=False), {}),
          ('C2 rigid', 'rigid', {}, {}),
          ('C3 independent, Laplacian w=1', 'independent', dict(w_lap=1.0), {}),
          ('C4 independent, Laplacian w=10', 'independent', dict(w_lap=10.0), {}),
          ('C5 consensus coupling a=0.5', 'independent', dict(a_couple=0.5), {}),
          ('C6 consensus coupling a=2', 'independent', dict(a_couple=2.0, c_gain=0.5), {})],
    # stage D: velocity (damping) weight of the nominal LQR
    'D': [('D0 q_vel = 1/(0.2 m/s)^2', 'independent', {}, {}),
          ('D1 q_vel = 1/(0.1 m/s)^2', 'independent', dict(q_vel=100.0), {}),
          ('D2 q_vel = 1/(0.05 m/s)^2', 'independent', dict(q_vel=400.0), {}),
          ('D3 q_vel = 1/(0.02 m/s)^2', 'independent', dict(q_vel=2500.0), {}),
          ('D4 q_vel 1/0.05^2, return x100', 'independent', dict(q_vel=400.0, r_u_ret=2.5e13), {})],
    # stage E: which satellites suspend slot tracking while the barrier is armed
    'E': [('E0 all satellites hold', 'independent', dict(hold_selective=False), {}),
          ('E1 only dodgers hold', 'independent', dict(hold_selective=True), {}),
          ('E2 only dodgers, margin 1.5 sig', 'independent', dict(hold_selective=True, hold_margin=1.5), {}),
          ('E3 only dodgers, return x100', 'independent', dict(hold_selective=True, r_u_ret=2.5e13), {})],
    # stage F: what to do when a later CDM clears the alert before TCA
    'F': [('F0 stay armed until TCA', 'independent', dict(disarm_on_clear=False), {}),
          ('F1 disarm when alert clears', 'independent', dict(disarm_on_clear=True), {})],
}


def summarize(name, rs, base):
    arm = [o for o in rs if o['armed_ever']]
    dva = np.array([1e3 * (o['dv_total'].mean() - base[o['event_id']]['dv_total'].mean()) for o in arm])
    dvpre = np.array([1e3 * (o['dv_pre'].mean() - base[o['event_id']]['dv_pre'].mean()) for o in arm])
    pcf = np.array([o['pc_sat'].max() for o in rs])
    pc0 = np.array([base[o['event_id']]['pc_sat'].max() for o in rs])
    rec = dict(name=name, n=len(rs), n_armed=len(arm),
               n_hi_before=int(np.sum(pc0 >= 1e-4)), n_hi_after=int(np.sum(pcf >= 1e-4)),
               n_mid_before=int(np.sum(pc0 >= 1e-6)), n_mid_after=int(np.sum(pcf >= 1e-6)),
               dv_attr_mean=float(dva.mean()) if len(arm) else 0.0,
               dv_attr_med=float(np.median(dva)) if len(arm) else 0.0,
               dv_pre_attr_mean=float(dvpre.mean()) if len(arm) else 0.0,
               dmin=float(min(o['dmin'] for o in rs)),
               reformed=int(sum(o['reformed'] for o in arm)),
               t_reform_med=float(np.median([o['t_reform_h'] for o in arm])) if arm else 0.0,
               err_end_max=float(max(o['err_end'].max() for o in rs)))
    return rec


def fmt(r):
    return (f"{r['name']:34s} armed {r['n_armed']:3d}/{r['n']:3d}  Pc>=1e-4 {r['n_hi_before']:3d}->{r['n_hi_after']:3d}  "
            f"Pc>=1e-6 {r['n_mid_before']:3d}->{r['n_mid_after']:3d}  dv_attr mean/med {r['dv_attr_mean']:6.1f}/{r['dv_attr_med']:6.1f} "
            f"(pre {r['dv_pre_attr_mean']:5.1f}) mm/s  dmin {r['dmin']:6.1f} m  reformed {r['reformed']:3d}/{r['n_armed']:3d} "
            f"t_ref med {r['t_reform_med']:4.1f} h  err_end max {r['err_end_max']:6.1f} m")


if __name__ == '__main__':
    n, plant, stage = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    nj = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    evs = selected_events()[:n]
    BASE = BASES[stage]
    cfgs = STAGES[stage]
    if stage != 'A':
        cfgs = [(nm, mode, cc, dict(post_days=2.0, **s_)) for nm, mode, cc, s_ in cfgs]
    key = lambda cc, s_: (tuple(sorted((k, v) for k, v in cc.items() if k in NOMINAL_KEYS)), tuple(sorted(s_.items())))
    bases = {}
    for nm, mode, cc, s_ in cfgs:
        bases.setdefault(key(cc, s_), ({k: v for k, v in cc.items() if k in NOMINAL_KEYS}, s_))
    jobs = [(('none', kk), 'none', bc, s_, e) for kk, (bc, s_) in bases.items() for e in evs]
    jobs += [(nm, mode, cc, s_, e) for nm, mode, cc, s_ in cfgs for e in evs]
    res = Parallel(n_jobs=nj)(delayed(run)(e, mode, plant, ctrl=dict(BASE, **cc), sim=s_)
                              for nm, mode, cc, s_, e in jobs)
    out = []
    for nm, mode, cc, s_ in cfgs:
        base = {o['event_id']: o for (jn, jm, jc, js, je), o in zip(jobs, res) if jn == ('none', key(cc, s_))}
        rs = [o for (jn, jm, jc, js, je), o in zip(jobs, res) if jn == nm]
        rec = summarize(nm, rs, base)
        rec.update(stage=stage, plant=plant, ctrl=dict(BASE, **cc), sim=s_, mode=mode, n_events=n,
                   dv_base_mean=float(np.mean([1e3 * o['dv_total'].mean() for o in base.values()])),
                   err_base_med=float(np.median([np.median(o['err_end']) for o in base.values()])))
        out.append(rec)
        print(fmt(rec) + f"  | baseline dv {rec['dv_base_mean']:5.1f} mm/s err {rec['err_base_med']:4.1f} m", flush=True)
    f = 'results/hillclimb.pkl'
    old = pickle.load(open(f, 'rb')) if os.path.exists(f) else []
    old = [r for r in old if not (r['stage'] == stage and r['plant'] == plant)]
    pickle.dump(old + out, open(f, 'wb'))
