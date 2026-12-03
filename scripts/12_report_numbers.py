"""Collect every number and table quoted in the report into report/numbers.json
(read by report/build_report.py together with results/summary.json), so that the text cannot drift
from the data.

usage: 12_report_numbers.py [show_event_id] [show_sat]
"""
import sys, os, json, glob, pickle
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from swarmcam.control import CtrlConfig
from swarmcam.spacecraft import Bus

OUT = 'report/numbers.json'


def load(f):
    return pickle.load(open(f, 'rb'))


def e10(v):
    """1.2e-07 -> HTML '1.2x10^-7'."""
    if v == 0:
        return '0'
    m, e = f'{v:.1e}'.split('e')
    return f'{m}&times;10<sup>{int(e)}</sup>'


def extras(plant):
    """Numbers quoted in the prose of Section IV, computed directly from the per-run outcomes."""
    f = f'results/exp_{plant}.pkl'
    if not os.path.exists(f):
        return {}
    res = load(f)

    def by(cfg, seed=0):
        return {o['event_id']: o for o in res if o['cfg'] == cfg and o['seed'] == seed}

    n0, ind, rig = by('none'), by('independent'), by('rigid')
    ids = list(ind)
    arm = [e for e in ids if ind[e]['armed_ever']]
    un = [e for e in ids if e not in arm]
    pc0 = {e: float(n0[e]['pc_sat'].max()) for e in ids}
    pc1 = {e: float(ind[e]['pc_sat'].max()) for e in ids}
    pcr = {e: float(rig[e]['pc_sat'].max()) for e in ids}
    att = lambda a, e, k='dv_total': 1e3 * (a[e][k].mean() - n0[e][k].mean())
    dv = np.array([att(ind, e) for e in arm]); dvp = np.array([att(ind, e, 'dv_pre') for e in arm]); dvq = np.array([att(ind, e, 'dv_post') for e in arm])
    dvr = np.array([att(rig, e) for e in arm])
    lead = np.array([ind[e]['arm_tau_h'] for e in arm])
    tr = np.array([ind[e]['t_reform_h'] for e in arm if ind[e]['reformed']])
    Hm = np.array([ind[e]['H_min'] for e in arm]); Hr = np.array([rig[e]['H_min'] for e in arm if rig[e]['armed_ever']])
    pk = np.array([float(np.nanmax(ind[e]['pc_known'])) for e in arm]); pkr = np.array([float(np.nanmax(rig[e]['pc_known'])) for e in arm])
    imax = int(np.argmax(dv))
    x = dict(
        n=len(ids), n_armed=len(arm), n_unarmed=len(un),
        hi0=sum(v >= 1e-4 for v in pc0.values()), hi1=sum(v >= 1e-4 for v in pc1.values()),
        lo5_0=sum(v >= 1e-5 for v in pc0.values()), lo5_1=sum(v >= 1e-5 for v in pc1.values()),
        mid0=sum(v > 1e-6 for v in pc0.values()), mid1=sum(v > 1e-6 for v in pc1.values()),
        armed_hi0=sum(pc0[e] >= 1e-4 for e in arm), armed_mid0=sum(pc0[e] > 1e-6 for e in arm), armed_mid1=sum(pc1[e] > 1e-6 for e in arm),
        armed_pc1_max_e=e10(max(pc1[e] for e in arm)), armed_pc1_med_e=e10(float(np.median([max(pc1[e], 1e-300) for e in arm]))),
        armed_below_1e9=sum(pc1[e] < 1e-9 for e in arm),
        armed_worse=sum(pc1[e] > max(pc0[e], 1e-6) for e in arm),
        unarmed_hi0=sum(pc0[e] >= 1e-4 for e in un), unarmed_mid1=sum(pc1[e] > 1e-6 for e in un),
        unarmed_pc_max_e=e10(max([pc1[e] for e in un] or [0.0])),
        rigid_hi1=sum(v >= 1e-4 for v in pcr.values()), rigid_armed_mid1=sum(pcr[e] > 1e-6 for e in arm),
        pc_known_max_e=e10(float(pk.max())), pc_known_above=int(np.sum(pk > 1e-6)), pc_known_r_max_e=e10(float(pkr.max())), pc_known_r_above=int(np.sum(pkr > 1e-6)),
        H_min=float(Hm.min()), H_neg=int(np.sum(Hm < 0)), H_below_margin=int(np.sum(Hm < -0.3)), H_med=float(np.median(Hm)),
        Hr_min=float(Hr.min()), Hr_below_margin=int(np.sum(Hr < -0.3)),
        slack_d_e=e10(float(max(ind[e]['slack_d'] for e in ids))), slack_s_e=e10(float(max(ind[e]['slack_s'] for e in ids))),
        qp_fail=int(sum(o['qp_fail'] for o in res)), infeasible=int(sum(ind[e]['infeasible_plan'] for e in arm) + sum(rig[e]['infeasible_plan'] for e in arm)),
        dv_mean=float(dv.mean()), dv_med=float(np.median(dv)), dv_p90=float(np.percentile(dv, 90)), dv_max=float(dv.max()), dv_max_eid=int(arm[imax]),
        dv_max_lead=float(lead[imax]), dv_pre=float(dvp.mean()), dv_post=float(dvq.mean()), dv_pre_pct=float(100 * dvp.mean() / dv.mean()),
        dv_pre_med=float(np.median(dvp)), dv_pre_max=float(dvp.max()),
        dv_base=float(np.mean([1e3 * n0[e]['dv_total'].mean() for e in ids])),
        dv_rigid=float(dvr.mean()), dv_rigid_med=float(np.median(dvr)), rigid_ratio=float(dvr.mean() / dv.mean()),
        rigid_cheaper=int(np.sum(dvr < dv)),
        lead_med=float(np.median(lead)), lead_min=float(lead.min()), lead_lt6=int(np.sum(lead < 6)),
        dv_lead_lt12=float(dv[lead < 12].mean()) if np.any(lead < 12) else 0.0, dv_lead_ge12=float(dv[lead >= 12].mean()) if np.any(lead >= 12) else 0.0,
        n_lead_lt12=int(np.sum(lead < 12)), n_lead_ge12=int(np.sum(lead >= 12)),
        reformed=int(sum(ind[e]['reformed'] for e in arm)), t_ref_med=float(np.median(tr)), t_ref_p90=float(np.percentile(tr, 90)), t_ref_max=float(tr.max()),
        not_reformed=len(arm) - int(sum(ind[e]['reformed'] for e in arm)),
        err_end_max=float(max(ind[e]['err_end'].max() for e in arm)),
        rigid_reformed=int(sum(rig[e]['reformed'] for e in arm)),
        dmin=float(min(ind[e]['dmin'] for e in ids)), dmin_none=float(min(n0[e]['dmin'] for e in ids)), dmin_rigid=float(min(rig[e]['dmin'] for e in ids)),
        ret_switch_max=int(max(o.get('ret_switches', 0) for o in res)),
        prop_g=float(1e3 * np.mean([np.mean(ind[e]['prop_used']) for e in arm])),
    )
    i2, n2 = by('independent', 1), by('none', 1)
    if i2:
        a2 = [e for e in i2 if i2[e]['armed_ever']]
        x.update(s1_hi0=sum(n2[e]['pc_sat'].max() >= 1e-4 for e in n2), s1_hi1=sum(i2[e]['pc_sat'].max() >= 1e-4 for e in i2),
                 s1_mid1=sum(i2[e]['pc_sat'].max() > 1e-6 for e in i2), s1_armed=len(a2),
                 s1_armed_mid1=sum(i2[e]['pc_sat'].max() > 1e-6 for e in a2),
                 s1_dv=float(np.mean([1e3 * (i2[e]['dv_total'].mean() - n2[e]['dv_total'].mean()) for e in a2])),
                 s1_reformed=int(sum(i2[e]['reformed'] for e in a2)), s1_dmin=float(min(i2[e]['dmin'] for e in i2)))
    npair = by('indep_nopair')
    if npair:
        x.update(np_dmin=float(min(npair[e]['dmin'] for e in npair)), np_same=int(sum(abs(npair[e]['dmin'] - ind[e]['dmin']) < 1e-6 for e in ids)),
                 np_viol=int(sum(npair[e]['dmin'] < 30.0 for e in npair)))
    c, cn, c0 = by('indep_compact'), by('indep_compact_nopair'), by('none_compact')
    if c:
        ac = [e for e in c if c[e]['armed_ever']]
        x.update(c_armed=len(ac), c_viol_off=int(sum(cn[e]['dmin'] < 30.0 for e in ac)), c_viol_on=int(sum(c[e]['dmin'] < 29.9 for e in ac)),
                 c_min_off=float(min(cn[e]['dmin'] for e in ac)), c_min_on=float(min(c[e]['dmin'] for e in ac)), c_min_none=float(min(c0[e]['dmin'] for e in c0)),
                 c_dv_on=float(np.mean([1e3 * (c[e]['dv_total'].mean() - c0[e]['dv_total'].mean()) for e in ac])),
                 c_dv_off=float(np.mean([1e3 * (cn[e]['dv_total'].mean() - c0[e]['dv_total'].mean()) for e in ac])),
                 c_active=int(sum(abs(c[e]['dmin'] - cn[e]['dmin']) > 0.5 for e in ac)),
                 c_slack_s_e=e10(float(max(c[e]['slack_s'] for e in c))),
                 c_hi1=sum(c[e]['pc_sat'].max() >= 1e-4 for e in c), c_armed_mid1=sum(c[e]['pc_sat'].max() > 1e-6 for e in ac),
                 c_armed_mid1_off=sum(cn[e]['pc_sat'].max() > 1e-6 for e in ac))
    d = by('indep_disarm')
    if d:
        early = [e for e in arm if not d[e]['armed_last']]
        worse = [e for e in early if d[e]['pc_sat'].max() > max(pc0[e], 1e-6)]
        x.update(d_early=len(early), d_worse=len(worse), d_worse_eid=int(worse[0]) if worse else 0,
                 d_worse_pc0_e=e10(pc0[worse[0]]) if worse else '', d_worse_pc1_e=e10(float(d[worse[0]]['pc_sat'].max())) if worse else '',
                 d_worse_fix_e=e10(pc1[worse[0]]) if worse else '',
                 d_dv=float(np.mean([att(d, e) for e in arm])), d_dv_early=float(np.mean([att(d, e) for e in early])) if early else 0.0,
                 f_dv_early=float(np.mean([att(ind, e) for e in early])) if early else 0.0,
                 d_tref_early=float(np.median([d[e]['t_reform_h'] for e in early])) if early else 0.0,
                 f_tref_early=float(np.median([ind[e]['t_reform_h'] for e in early])) if early else 0.0,
                 d_mid1=sum(d[e]['pc_sat'].max() > 1e-6 for e in arm), d_hi1=sum(d[e]['pc_sat'].max() >= 1e-4 for e in d))
    return x


def main():
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    N = dict(old.get('N', {}))
    if len(sys.argv) > 1:
        N['show_eid'] = int(sys.argv[1])
    if len(sys.argv) > 2:
        N['show_sat'] = int(sys.argv[2])

    # ------------------------------------------------------------------ data set
    import pandas as pd
    evs = load('data/kelvins/events.pkl')
    N['n_events'] = len(evs)
    N['n_cdms'] = int(sum(len(e.cdms) for e in evs))
    d = pd.read_csv('data/kelvins/train_data.csv', usecols=['event_id'])
    N['n_cdms_raw'], N['n_events_raw'] = int(len(d)), int(d['event_id'].nunique())

    d = np.load('results/pc_validation.npz')
    m = (d['esa'] > -10) & (d['ours'] > -10)
    dd = d['ours'][m] - d['esa'][m]
    N['pc_med'], N['pc_n'] = float(np.median(dd)), int(m.sum())
    N['pc_mad'] = float(np.median(np.abs(dd - np.median(dd))))
    N['pc_within_01'] = float(100 * np.mean(np.abs(dd) < 0.1))
    scr = load('results/screen.pkl')
    for k, t in ((4, 1e-4), (5, 1e-5), (6, 1e-6)):
        N[f'scr_swarm_{k}'] = int(np.sum(scr['peak'] >= t)); N[f'scr_single_{k}'] = int(np.sum(scr['single'] >= t))
    N['scr_ratio'] = N['scr_swarm_4'] / max(N['scr_single_4'], 1)
    N['hf_cand'] = N['scr_swarm_6']

    # ------------------------------------------------------------------ bus / controller constants
    bus = Bus()
    cfg = CtrlConfig()
    N['a_max_mm'] = 1e3 * bus.a_max
    N['ud_frac'] = cfg.ud_frac
    n = 1.1e-3
    from swarmcam.relmotion import hcw_matrices
    from swarmcam.control import lqr_gain
    A, B = hcw_matrices(n)
    K, P = lqr_gain(n, cfg.q_pos, cfg.q_vel, cfg.r_u)[:2]
    for nm, K_ in (('', K), ('_ret', lqr_gain(n, cfg.q_pos, cfg.q_vel, cfg.r_u_ret)[0])):
        lam = np.linalg.eigvals(A - B @ K_)
        N['tc_slow_h' + nm] = float(1 / (-lam.real).min() / 3600)
        N['tc_fast_h' + nm] = float(1 / (-lam.real).max() / 3600)
    import scipy.linalg as sla
    Q = np.diag([cfg.q_pos] * 3 + [cfg.q_vel] * 3)
    S = P @ B @ B.T @ P / cfg.r_u
    N['mu'] = float(sla.eigh(Q + S, P, eigvals_only=True).min())
    N['mu0'] = float(sla.eigh(Q, P, eigvals_only=True).min())
    N['mu_e'] = e10(N['mu']); N['mu_tc_h'] = float(1 / N['mu'] / 3600)
    N['rate_slow_e'] = e10(float(2 / (N['tc_slow_h'] * 3600)))
    N['mu_tc_d'] = float(1 / N['mu'] / 86400)

    # ------------------------------------------------------------------ simulator validation
    pv = load('results/propagator_validation.pkl')
    N['energy_err'] = float(pv['energy_rel_err_10s_1day'])
    N['rk4_order'] = float(pv['rk4_order'])
    N['raan_num'], N['raan_ana'] = float(pv['J2_raan_rate_num_deg_day']), float(pv['J2_raan_rate_analytic_deg_day'])
    for k in ('1.6h', '6h', '24h', '48h'):
        N['hcw_err_' + k.replace('.', '')] = float(pv[f'hcw_slot_prediction_error_m_after_{k} (mean,max)'][0])
    tc = load('results/theory_checks.pkl')
    N['l1_n'] = int(tc['L1']['n']); N['l1_worst'] = float(tc['L1']['worst'])
    N['l2_err'] = float(tc['L2']['sens_err']); N['p3_err'] = float(tc['P3']); N['p3_need_mm'] = 1e3 * float(tc.get('P3_need', np.nan)); N['p3_n'] = int(tc.get('P3_n', 0))

    # high-fidelity screening (slot geometry: natural trajectories deform under J2 + drag)
    if os.path.exists('results/screen_hifi.pkl'):
        sh = load('results/screen_hifi.pkl')
        pk = np.array([r['peak2'] for r in sh['res']])
        N['hf_cand'] = len(pk)
        for k, t in ((4, 1e-4), (5, 1e-5), (6, 1e-6)):
            N[f'hf_scr_{k}'] = int(np.sum(pk >= t))
        dm = np.array([r['slot_dmin'] for r in sh['res']])
        N['slot_dmin'], N['slot_dmin_med'] = float(dm.min()), float(np.median(dm))
        lin_sel = set(load('results/screen.pkl')['selected'])
        N['hf_lin_common'] = len(lin_sel & set(sh['selected']))

    # showcase event
    if 'show_eid' in N:
        for plant in ('hifi', 'linear'):
            f = f"results/show_{plant}_{N['show_eid']}_independent.pkl"
            if os.path.exists(f):
                o = load(f)
                on = load(f.replace('independent', 'none'))
                orr = load(f.replace('independent', 'rigid')) if os.path.exists(f.replace('independent', 'rigid')) else None
                c = o['cdms'][-1]
                N['show_sat'] = int(np.argmax(o['pc_slot'])) + 1
                N['show'] = dict(plant=plant, n_cdm=len(o['cdms']), first_tau_d=o['cdms'][0].tau / 86400, w_kms=float(np.linalg.norm(c.w)) / 1e3,
                                 miss_chief=float(np.linalg.norm(c.rho)), arm_h=float(o['arm_tau_h']), pc0=float(on['pc_sat'].max()), pc1=float(o['pc_sat'].max()),
                                 pc0_e=e10(float(on['pc_sat'].max())), pc1_e=e10(float(o['pc_sat'].max())),
                                 pcsw0_e=e10(float(on['pc_swarm'])), pcsw1_e=e10(float(o['pc_swarm'])),
                                 dv=float(1e3 * (o['dv_total'].mean() - on['dv_total'].mean())), dv_pre=float(1e3 * (o['dv_pre'].mean() - on['dv_pre'].mean())),
                                 dv_max=float(1e3 * (o['dv_total'] - on['dv_total']).max()), dv_base=float(1e3 * on['dv_total'].mean()),
                                 dmin=float(o['dmin']), t_reform=float(o['t_reform_h']), n_plans=int(o['n_plans']), H_min=float(o['H_min']),
                                 err_max=float(o['log']['err'].max()), sig_max=float(np.sqrt(np.linalg.eigvalsh(c.C2).max())), sig_min=float(np.sqrt(np.linalg.eigvalsh(c.C2).min())),
                                 n_dodgers=int(np.sum((o['dv_pre'] - on['dv_pre']) > 1e-3)))
                lg = o['log']; tl = (lg['t'] - o['k_tca'] * o['Ts']) / 3600.0
                arm = lg['armed'].astype(bool) & (tl < 0)
                un = np.linalg.norm(lg['u'], axis=2)                       # (T, N) commanded acceleration
                dt = lg['t'][1] - lg['t'][0]
                dva = 1e3 * (un * arm[:, None]).sum(axis=0) * dt           # delta-v spent while the barrier is armed
                dod = np.where(dva > 1.0)[0]
                kb = np.where(arm & (un.max(axis=1) > 2e-4))[0]
                N['show'].update(dodgers=', '.join(str(i + 1) for i in dod), n_dodgers=len(dod), dodge_dv_min=float(dva[dod].min()), dodge_dv_max=float(dva[dod].max()),
                                 burn_first_h=float(-tl[kb[0]]), burn_last_h=float(-tl[kb[-1]]), err_max_km=float(lg['err'].max() / 1e3),
                                 h_min0=float(np.nanmin(lg['h'][np.where(arm)[0][0]])), h_pos_h=float(-tl[np.where(arm & (np.nanmin(lg['h'], axis=1) >= 0))[0][0]]),
                                 unarmed_dv=float(dva[[i for i in range(8) if i not in dod]].max()))
                if orr is not None:
                    N['show'].update(r_dv=float(1e3 * (orr['dv_total'].mean() - on['dv_total'].mean())), r_pc1_e=e10(float(orr['pc_sat'].max())),
                                     r_dmin=float(orr['dmin']), r_t_reform=float(orr['t_reform_h']), r_reformed=bool(orr['reformed']))
                break
        f = f"results/show_linear_{N['show_eid']}_independent.pkl"
        if os.path.exists(f):
            N['fig1_sat'] = int(np.argmax(load(f)['pc_slot'])) + 1

    # other events shown in the videos
    vid = {}
    for plant, eid in (('hifi', 7303), ('linear', 283)):
        f = f'results/show_{plant}_{eid}_independent.pkl'
        if not os.path.exists(f):
            continue
        o, on = load(f), load(f.replace('independent', 'none'))
        lg = o['log']; tl = (lg['t'] - o['k_tca'] * o['Ts']) / 3600.0
        arm = lg['armed'].astype(bool) & (tl < 0)
        dva = 1e3 * (np.linalg.norm(lg['u'], axis=2) * arm[:, None]).sum(axis=0) * (lg['t'][1] - lg['t'][0])
        dod = np.where(dva > 1.0)[0]
        vid[f'e{eid}'] = dict(arm_h=float(o['arm_tau_h']), pc0_e=e10(float(on['pc_sat'].max())), pc1_e=e10(float(o['pc_sat'].max())), n_dodgers=len(dod),
                              dodgers=', '.join(str(i + 1) for i in dod), dodge_dv_max=float(dva.max()), dv=float(1e3 * (o['dv_total'].mean() - on['dv_total'].mean())),
                              t_reform=float(o['t_reform_h']), reformed=bool(o['reformed']), err_max_km=float(lg['err'].max() / 1e3), dmin=float(o['dmin']))
    N['vid'] = vid

    # pairwise-barrier showcase (video V5)
    pf = sorted(glob.glob('results/show_linear_*_indep_compact_nopair.pkl'))
    if pf:
        eid = int(os.path.basename(pf[-1]).split('_')[2])
        a, b = load(f'results/show_linear_{eid}_indep_compact.pkl'), load(pf[-1])
        N['pair_eid'] = eid
        N['pair'] = dict(dmin_on=float(a['dmin']), dmin_off=float(b['dmin']), arm_h=float(a['arm_tau_h']),
                         dv_on=float(1e3 * a['dv_total'].mean()), dv_off=float(1e3 * b['dv_total'].mean()))

    # hill-climb stage G: the full high-fidelity experiment with the earlier pairwise braking acceleration (0.5 a_max)
    if os.path.exists('results/exp_hifi_brake025.pkl'):
        rg = load('results/exp_hifi_brake025.pkl')
        gb = lambda c: {o['event_id']: o for o in rg if o['cfg'] == c and o['seed'] == 0}
        g0, gi, gn = gb('none'), gb('independent'), gb('indep_nopair')
        off = [float(g0[e]['err_end'].max()) for e in g0 if g0[e]['err_end'].max() > 15.0]
        ga = [e for e in gi if gi[e]['armed_ever']]
        N['g'] = dict(n=len(g0), none_off=len(off), err_lo=min(off), err_hi=max(off), n_armed=len(ga),
                      not_reformed=int(sum(not gi[e]['reformed'] for e in ga)),
                      dv_extra=float(np.mean([1e3 * (gi[e]['dv_total'].mean() - gn[e]['dv_total'].mean()) for e in gi])),
                      dv_extra_max=float(np.max([1e3 * (gi[e]['dv_total'].mean() - gn[e]['dv_total'].mean()) for e in gi])),
                      dmin=float(min(gi[e]['dmin'] for e in gi)), dmin_np=float(min(gn[e]['dmin'] for e in gn)))

    # formation-acquisition runs (Theorem 2)
    if 'show_eid' in N:
        st = {}
        for key, plant, nm in (('ideal', 'linear', 'stab_ideal'), ('lin', 'linear', 'stab_real'), ('hf', 'hifi', 'stab_real')):
            f = f"results/show_{plant}_{N['show_eid']}_{nm}.pkl"
            if not os.path.exists(f):
                continue
            lg = load(f)['log']
            V = lg['V'] / lg['V'][0]
            th = lg['t'] / 3600
            rms = np.linalg.norm(lg['err'], axis=1) / np.sqrt(8)
            st[key] = dict(v_end=float(V[-1]), v_end_e=e10(float(V[-1])), max_increase=float(np.max(np.diff(V))), monotone=bool(np.all(np.diff(V) <= 0)),
                           rms0=float(rms[0]), rms_peak=float(rms.max()), rms_floor=float(np.median(rms[th > th[-1] - 24])), v_floor_e=e10(float(np.median(V[th > th[-1] - 24]))),
                           below_env=bool(np.all(V <= np.exp(-N['mu'] * lg['t']) * (1 + 1e-9))), hours=float(th[-1]),
                           t_20m=float(th[np.where(lg['err'].max(axis=1) > 20)[0][-1]]) if (lg['err'].max(axis=1) > 20).any() else 0.0)
        N['stab'] = st

    # ------------------------------------------------------------------ hill climb
    if os.path.exists('results/hillclimb.pkl'):
        hc = [r for r in load('results/hillclimb.pkl') if r['plant'] == 'linear']
        N['hc_n'] = int(max(r.get('n_events', r['n']) for r in hc))
        N['hc'] = {r['name'].split()[0]: dict(dv=r['dv_attr_mean'], ref=r['reformed'], arm=r['n_armed'], tmed=r['t_reform_med'],
                                              hi0=r['n_hi_before'], hi1=r['n_hi_after'], mid0=r['n_mid_before'], mid1=r['n_mid_after'],
                                              dmin=r['dmin'], dv_pre=r['dv_pre_attr_mean']) for r in hc}

    # ------------------------------------------------------------------ experiments
    out = dict(N=N)
    summ = json.load(open('results/summary.json')) if os.path.exists('results/summary.json') else {}
    T = summ.get('table', {})
    short = dict(linear='lin', hifi='hf')
    for plant, s in short.items():
        if f'{plant}/independent/seed0' not in T:
            continue
        d_ = dict(summ.get('outcomes', {}).get(plant, {}))
        d_.update({k: v for k, v in T[f'{plant}/independent/seed0'].items() if k not in d_})
        d_.update({'th_' + k: v for k, v in summ.get('theory', {}).get(plant, {}).items()})
        d_['reformed_pct'] = 100 * d_['reformed'] / max(d_['armed'], 1)
        d_['risk_ratio'] = d_['risk_sum_before'] / max(d_['risk_sum_after'], 1e-300)
        d_['risk_red_pct'] = 100 * (1 - d_['risk_sum_after'] / d_['risk_sum_before'])
        d_['risk_before_e'], d_['risk_after_e'] = e10(d_['risk_sum_before']), e10(d_['risk_sum_after'])
        out[s] = d_
        out[s + 'x'] = extras(plant)
        for cfgk, tag in (('rigid/seed0', 'r'), ('independent/seed1', '2'), ('indep_nopair/seed0', 'np'), ('none/seed0', '0'), ('none/seed1', '02'),
                          ('indep_compact/seed0', 'c'), ('indep_compact_nopair/seed0', 'cnp'), ('none_compact/seed0', 'c0'),
                          ('indep_disarm/seed0', 'd')):
            if f'{plant}/{cfgk}' in T:
                out[s + tag] = T[f'{plant}/{cfgk}']
        if s + 'r' in out:
            out[s]['rigid_ratio'] = out[s + 'r']['dv_mean'] / out[s]['dv_mean']
    N['ret_switch_max'] = max([out[s + 'x'].get('ret_switch_max', 0) for s in short.values() if s + 'x' in out] or [0])

    # results table (HTML)
    rows = []
    names = [('none', 'no avoidance (formation keeping only)'), ('independent', 'CBF, independent barriers'), ('indep_nopair', 'CBF independent, no pairwise barrier'),
             ('rigid', 'CBF, rigid translation'), ('indep_disarm', 'CBF independent, disarm when alert clears (rejected, stage F)'),
             ('none_compact', '40 % formation: no avoidance'), ('indep_compact', '40 % formation: CBF independent'),
             ('indep_compact_nopair', '40 % formation: CBF independent, no pairwise barrier')]
    for plant, pname in (('linear', 'HCW plant'), ('hifi', 'High-fidelity plant')):
        if f'{plant}/none/seed0' not in T:
            continue
        rows.append(f"<tr class='sub'><td colspan='10'>{pname} ({T[f'{plant}/none/seed0']['n']} real alert events)</td></tr>")
        for cfgk, cname in names:
            for seed in (0, 1):
                t = T.get(f'{plant}/{cfgk}/seed{seed}')
                if t is None:
                    continue
                isnone = cfgk.startswith('none')
                cls = ' class="win"' if cfgk == 'independent' and seed == 0 else ''
                rows.append(
                    f"<tr{cls}><td>{cname}{', 2nd noise seed' if seed else ''}</td>"
                    f"<td class='num'>{t['armed'] if not isnone else '&ndash;'}</td>"
                    f"<td class='num'>{t['hi_after']}</td><td class='num'>{t['mid_after']}</td>"
                    f"<td class='num'>{e10(t['risk_sum_after'])}</td>"
                    + (f"<td class='num'>&ndash;</td><td class='num'>&ndash;</td>" if isnone else
                       f"<td class='num'>{t['dv_mean']:.1f} / {t['dv_med']:.1f} / {t['dv_p90']:.0f}</td><td class='num'>{t['dv_sat_max']:.0f}</td>")
                    + f"<td class='num'>{t['dv_total_mean_all']:.1f}</td><td class='num'>{t['dmin']:.1f}</td>"
                    + (f"<td class='num'>&ndash;</td>" if isnone else f"<td class='num'>{t['reformed']}/{t['armed']} ({t['t_reform_med']:.0f} h)</td>") + "</tr>")
    out['html'] = dict(old.get('html', {}))
    out['html']['results'] = (
        "<table class='wide'><caption><b>Table 2.</b> Results over all real alert events (noise seed 0 unless noted). Risk columns are evaluated on the final CDM of "
        "each event: number of events whose largest member \\(P_c\\) is \\(\\ge10^{-4}\\) and \\(>10^{-6}\\), and the sum over events of the swarm collision "
        "probability. Avoidance \\(\\Delta v\\) is per satellite, armed events only, paired difference to the no-avoidance run (mean / median / 90th percentile; "
        "max = worst single satellite). Total \\(\\Delta v\\) is the mean over all events and satellites including station keeping over the four simulated days. "
        "Re-formed: armed events on which all slot errors are below 20 m within two days after TCA, with the median time.</caption>"
        "<tr><th>Controller</th><th class='num'>armed<br>events</th><th class='num'>events<br>\\(P_c\\ge10^{-4}\\)</th><th class='num'>events<br>\\(P_c>10^{-6}\\)</th>"
        "<th class='num'>\\(\\sum P_c^{\\mathrm{swarm}}\\)</th><th class='num'>avoidance \\(\\Delta v\\)<br>[mm/s]</th><th class='num'>max<br>[mm/s]</th>"
        "<th class='num'>total \\(\\Delta v\\)<br>[mm/s]</th><th class='num'>min. sep.<br>[m]</th><th class='num'>re-formed<br>(median)</th></tr>"
        + ''.join(rows) + "</table>")
    json.dump(out, open(OUT, 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != 'html'}, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
