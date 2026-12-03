"""Experiment-level figures (validation of the data pipeline, outcomes over all real events,
delta-v, pairwise-barrier ablation, hill-climb log, fidelity comparison) and the summary table.

usage: 10_figures_exp.py [which ...]   which in: validation outcomes dv pairwise hillclimb theory table
"""
import sys, os, json
import numpy as np
sys.path.insert(0, 'scripts')
from figstyle import *
from matplotlib.lines import Line2D

PLANTS = [('linear', 'HCW plant'), ('hifi', 'High-fidelity plant')]
FLOOR = 1e-12


def exp(plant):
    f = f'results/exp_{plant}.pkl'
    return load(f) if os.path.exists(f) else None


def by(res, cfg, seed=0):
    return {o['event_id']: o for o in res if o['cfg'] == cfg and o['seed'] == seed}


def ecdf(ax, x, **kw):
    x = np.sort(np.asarray(x))
    ax.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where='post', **kw)


# ------------------------------------------------------------------------------------------ fig 2
def fig_validation():
    d = np.load('results/pc_validation.npz')
    ours, esa = d['ours'], d['esa']
    m = (esa > -10) & (ours > -10)
    scr = load('results/screen.pkl')
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.9), gridspec_kw=dict(wspace=0.45, width_ratios=[1.05, 1, 1]))
    ax = axs[0]
    hb = ax.hexbin(esa[m], ours[m], gridsize=70, bins='log', cmap=matplotlib.colors.LinearSegmentedColormap.from_list('seq', SEQ),
                   mincnt=1, linewidths=0)
    ax.plot([-10, -1.5], [-10, -1.5], color=INK, lw=0.9, ls='--')
    ax.set_xlim(-10, -1.5); ax.set_ylim(-10, -1.5); ax.set_aspect('equal')
    ax.set_xlabel('ESA risk in the CDM,  ' + r'$\log_{10}P_c$'); ax.set_ylabel('recomputed (this work),  ' + r'$\log_{10}P_c$')
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label('CDMs per bin', fontsize=8); cb.outline.set_visible(False)
    ax.set_title(f'{m.sum():,} real CDMs', fontsize=9, loc='left')
    ax = axs[1]
    dd = ours[m] - esa[m]
    ax.hist(np.clip(dd, -2, 2), bins=np.linspace(-2, 2, 81), color=BLUE, edgecolor='white', linewidth=0.3)
    ax.set_xlabel('recomputed minus ESA,  ' + r'$\Delta\log_{10}P_c$'); ax.set_ylabel('CDMs')
    ax.set_title(f'median {np.median(dd):+.3f},  MAD {np.median(np.abs(dd - np.median(dd))):.3f} decades', fontsize=9, loc='left')
    ax = axs[2]
    thr = [1e-4, 1e-5, 1e-6]
    single = [int(np.sum(scr['single'] >= t)) for t in thr]
    swarm = [int(np.sum(scr['peak'] >= t)) for t in thr]
    x = np.arange(3)
    b1 = ax.bar(x - 0.19, single, 0.36, color=INK2, label='single ESA satellite')
    b2 = ax.bar(x + 0.19, swarm, 0.36, color=BLUE, label='8-satellite swarm (any member)')
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f'{int(b.get_height())}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r'$\geq10^{-4}$', r'$\geq10^{-5}$', r'$\geq10^{-6}$'])
    ax.set_xlabel('peak ' + r'$P_c$' + ' on a real CDM, 15 min to 2 d before TCA'); ax.set_ylabel(f'events (of {len(scr["peak"]):,})')
    ax.legend(loc='upper left'); ax.grid(axis='x', visible=False)
    ax.set_title('Real events that threaten the formation', fontsize=9, loc='left')
    for a, l in zip(axs, 'abc'):
        panel_label(a, l, x=-0.12)
    fig.savefig('figures/fig02_validation.png', bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------------------------------ fig 5
def fig_outcomes():
    avail = [(p, n) for p, n in PLANTS if exp(p) is not None]
    fig, axs = plt.subplots(len(avail), 1, figsize=(11.0, 3.9 * len(avail)), squeeze=False, gridspec_kw=dict(hspace=0.42))
    stats = {}
    for ax, (plant, pname) in zip(axs[:, 0], avail):
        res = exp(plant)
        b, a = by(res, 'none'), by(res, 'independent')
        ids = sorted(b, key=lambda i: -b[i]['pc_sat'].max())
        p0 = np.array([b[i]['pc_sat'].max() for i in ids])
        p1 = np.array([a[i]['pc_sat'].max() for i in ids])
        armed = np.array([a[i]['armed_ever'] for i in ids])
        x = np.arange(len(ids))
        y0, y1 = np.maximum(p0, FLOOR), np.maximum(p1, FLOOR)
        for xi, u0, u1, ar in zip(x, y0, y1, armed):
            if ar:
                ax.plot([xi, xi], [u0, u1], color=BLUE, lw=0.8, alpha=0.55, zorder=2)
        ax.scatter(x, y0, s=16, facecolor='white', edgecolor=INK2, linewidth=1.0, zorder=3, label='no avoidance')
        ax.scatter(x[armed], y1[armed], s=16, color=BLUE, edgecolor='white', linewidth=0.4, zorder=4, label='with CBF avoidance (barrier armed)')
        ax.scatter(x[~armed], y1[~armed], s=14, color=INK2, marker='x', linewidth=0.9, zorder=4, label='alert not confirmed inside 24 h: barrier never armed')
        ax.axhline(1e-4, color=RED, lw=0.9, ls='--'); ax.axhline(1e-6, color=GREEN, lw=0.9, ls='--')
        ax.text(len(ids) - 0.5, 1.4e-4, 'alert threshold ' + r'$10^{-4}$', ha='right', fontsize=7.5, color=INK2)
        ax.text(len(ids) - 0.5, 1.4e-6, 'barrier target ' + r'$10^{-6}$', ha='right', fontsize=7.5, color=INK2)
        ax.set_yscale('log'); ax.set_ylim(FLOOR / 3, 3e-2); ax.set_xlim(-1.5, len(ids) + 0.5)
        ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]); ax.set_yticklabels([r'$\leq10^{-12}$', r'$10^{-10}$', r'$10^{-8}$', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$'])
        ax.set_ylabel('max member ' + r'$P_c$' + ' at TCA\n(final real CDM)')
        ax.set_xlabel(f'{len(ids)} real conjunction events, sorted by unmitigated risk')
        ax.grid(axis='x', visible=False)
        s = dict(n=len(ids), armed=int(armed.sum()), hi0=int(np.sum(p0 >= 1e-4)), hi1=int(np.sum(p1 >= 1e-4)),
                 mid0=int(np.sum(p0 > 1e-6)), mid1=int(np.sum(p1 > 1e-6)),
                 armed_hi0=int(np.sum(p0[armed] >= 1e-4)), armed_hi1=int(np.sum(p1[armed] >= 1e-4)),
                 armed_mid0=int(np.sum(p0[armed] > 1e-6)), armed_mid1=int(np.sum(p1[armed] > 1e-6)))
        stats[plant] = s
        ax.set_title(f"{pname}:  events above the alert threshold {s['hi0']} -> {s['hi1']};  above "
                     + r'$10^{-6}$' + f" {s['mid0']} -> {s['mid1']}   (barrier armed on {s['armed']} of {s['n']} events)",
                     fontsize=9.5, loc='left')
        ax.legend(loc='lower left', ncol=3, fontsize=7.5, bbox_to_anchor=(0.0, -0.36), columnspacing=1.2)
    fig.savefig('figures/fig05_outcomes.png', bbox_inches='tight')
    plt.close(fig)
    return stats


# ------------------------------------------------------------------------------------------ fig 6
def attributable(res, cfg, base='none', seed=0, which='dv_total'):
    b, a = by(res, base, seed), by(res, cfg, seed)
    ids = [i for i in a if a[i]['armed_ever']]
    return np.array([1e3 * (a[i][which].mean() - b[i][which].mean()) for i in ids]), ids


def fig_dv():
    avail = [(p, n) for p, n in PLANTS if exp(p) is not None]
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.9), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    out = {}
    for plant, pname in avail:
        res = exp(plant)
        for cfg, col, lab in (('independent', BLUE, 'independent'), ('rigid', ORANGE, 'rigid')):
            dv, ids = attributable(res, cfg)
            ecdf(ax, np.maximum(dv, 0.3), color=col, lw=1.8, ls='-' if plant == 'hifi' else '--',
                 label=f"{lab}, {'hi-fi' if plant == 'hifi' else 'HCW'}")
            out[(plant, cfg)] = dv
    ax.set_xscale('log'); ax.set_xlabel('avoidance + return ' + r'$\Delta v$' + ' per satellite [mm/s]'); ax.set_ylabel('fraction of armed events')
    ax.set_xlim(0.3, 2000); ax.set_ylim(0, 1)
    ax.legend(loc='upper left', fontsize=7.5)
    ax.set_title('Fuel attributable to collision avoidance', fontsize=9, loc='left')
    ax = axs[1]
    for plant, pname in avail:
        res = exp(plant)
        dv, ids = attributable(res, 'independent')
        a = by(res, 'independent')
        lead = np.array([a[i]['arm_tau_h'] for i in ids])
        ax.scatter(lead, np.maximum(dv, 0.3), s=16, color=AQUA if plant == 'hifi' else VIOLET, alpha=0.8, edgecolor='white', linewidth=0.4,
                   label=pname)
    ax.set_yscale('log'); ax.set_xlabel('lead time at arming [h before TCA]'); ax.set_ylabel(r'$\Delta v$' + ' per satellite [mm/s]')
    ax.legend(loc='upper left', fontsize=7.5)
    ax.set_title('Independent barriers: fuel vs warning time', fontsize=9, loc='left')
    ax = axs[2]
    labels, pre, post = [], [], []
    for plant, pname in avail:
        res = exp(plant)
        for cfg in ('independent', 'rigid'):
            p_, _ = attributable(res, cfg, which='dv_pre')
            q_, _ = attributable(res, cfg, which='dv_post')
            labels.append(f"{cfg}\n{'hi-fi' if plant == 'hifi' else 'HCW'}"); pre.append(p_.mean()); post.append(q_.mean())
    x = np.arange(len(labels))
    ax.bar(x, pre, 0.55, color=BLUE, label='before TCA (avoidance)')
    ax.bar(x, post, 0.55, bottom=np.maximum(pre, 0), color=SEQ[1], label='after TCA (return to slots)', edgecolor='white', linewidth=1.0)
    for xi, a_, b_ in zip(x, pre, post):
        ax.text(xi, max(a_, 0) + b_ + 2, f'{a_ + b_:.0f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5); ax.grid(axis='x', visible=False)
    ax.set_ylabel('mean ' + r'$\Delta v$' + ' per satellite [mm/s]'); ax.legend(loc='upper left', fontsize=7.5)
    ax.set_title('Where the fuel goes (mean over armed events)', fontsize=9, loc='left')
    for a_, l in zip(axs, 'abc'):
        panel_label(a_, l, x=-0.12)
    fig.savefig('figures/fig06_dv.png', bbox_inches='tight')
    plt.close(fig)
    return {f'{k[0]}_{k[1]}': dict(mean=float(v.mean()), median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()), n=len(v))
            for k, v in out.items()}


# ------------------------------------------------------------------------------------------ fig 7
def fig_pairwise():
    res = exp('linear')
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw=dict(wspace=0.28))
    out = {}
    for ax, (c_on, c_off, c_none, title) in zip(axs, (('indep_compact', 'indep_compact_nopair', 'none_compact', 'Compact formation (40 % scale), HCW plant'),
                                                  ('independent', 'indep_nopair', 'none', 'Nominal formation'))):
        series = [('linear', BLUE, 'HCW plant')]
        if c_on == 'independent' and exp('hifi') is not None:
            series.append(('hifi', AQUA, 'high-fidelity plant'))
        for plant, col, lab in series:
            r = exp(plant)
            on, off = by(r, c_on), by(r, c_off)
            ids = [i for i in on if on[i]['armed_ever']]
            d_on = np.array([on[i]['dmin'] for i in ids]); d_off = np.array([off[i]['dmin'] for i in ids])
            ax.scatter(d_off, d_on, s=20, color=col, edgecolor='white', linewidth=0.5, label=f'{lab} ({len(ids)} armed events)', zorder=3)
            out[f'{plant}_{c_on}'] = dict(n=len(ids), min_on=float(d_on.min()), min_off=float(d_off.min()),
                                         viol_off=int(np.sum(d_off < 30.0)), viol_on=int(np.sum(d_on < 29.5)),
                                         slack=float(max(on[i]['slack_s'] for i in ids)))
        lim = 1.05 * max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=':')
        ax.axhline(30, color=RED, lw=0.9, ls='--'); ax.axvline(30, color=RED, lw=0.9, ls='--')
        ax.text(lim, 32, r'$D_s$' + ' = 30 m', ha='right', va='bottom', fontsize=7.5, color=INK2)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal')
        ax.set_xlabel('minimum separation WITHOUT pairwise CBF [m]'); ax.set_ylabel('minimum separation WITH pairwise CBF [m]')
        ax.set_title(title, fontsize=9, loc='left'); ax.legend(loc='lower right', fontsize=7.5)
    panel_label(axs[0], 'a', x=-0.12); panel_label(axs[1], 'b', x=-0.12)
    fig.savefig('figures/fig07_pairwise.png', bbox_inches='tight')
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------ fig 9
def fig_hillclimb():
    hc = load('results/hillclimb.pkl')
    hc = [r for r in hc if r['plant'] == 'linear']
    fig, ax = plt.subplots(figsize=(8.8, 0.25 * len(hc) + 1.3))
    y, yt, labs = 0, [], []
    winners = {'A2', 'B8', 'C0', 'D2', 'E0', 'F0'}
    for st in 'ABCDEF':
        rows = [r for r in hc if r['stage'] == st]
        for r in rows:
            tag = r['name'].split()[0]
            col = BLUE if tag in winners else SEQ[1]
            ax.barh(y, r['dv_attr_mean'], 0.72, color=col)
            ax.text(r['dv_attr_mean'] + 3, y, f"{r['dv_attr_mean']:.0f} mm/s  |  re-formed {r['reformed']}/{r['n_armed']} ({r['t_reform_med']:.0f} h)  |  "
                    + r'$P_c\geq10^{-4}$: ' + f"{r['n_hi_before']}" + r'$\to$' + f"{r['n_hi_after']}" + r',  $\geq10^{-6}$: '
                    + f"{r['n_mid_before']}" + r'$\to$' + f"{r['n_mid_after']}  |  min sep. {r['dmin']:.0f} m",
                    va='center', fontsize=8.2, color=INK)
            yt.append(y); labs.append(r['name'])
            y += 1
        y += 0.6
    ax.set_yticks(yt); ax.set_yticklabels(labs, fontsize=8.2); ax.invert_yaxis()
    ax.set_xlabel('mean avoidance-attributable ' + r'$\Delta v$' + ' per satellite [mm/s] (paired with the no-avoidance run of the same event)', fontsize=8.5)
    ax.set_xlim(0, 3.0 * max(r['dv_attr_mean'] for r in hc)); ax.grid(axis='y', visible=False)
    n_ev = hc[0].get('n_events', 32)
    ax.set_title(f'Hill-climb log on {n_ev} real events (HCW plant): each stage starts from the previous winner (dark bars)', fontsize=9.5, loc='left', x=-0.25)
    fig.savefig('figures/fig09_hillclimb.png', bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------------------------------ fig 10
def fig_theory():
    """Empirical check of the two proven properties over all runs."""
    avail = [(p, n) for p, n in PLANTS if exp(p) is not None]
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.9), gridspec_kw=dict(wspace=0.3))
    out = {}
    cols = dict(linear=VIOLET, hifi=AQUA)
    for plant, pname in avail:
        res = exp(plant)
        runs = [o for o in res if o['cfg'] in ('independent', 'rigid') and o['armed_last']]
        Hm = np.array([o['H_min'] for o in runs])
        hl = np.array([np.nanmin(o['h_last']) for o in runs])
        pk = np.array([np.nanmax(o['pc_known']) for o in runs])
        ecdf(axs[0], np.clip(Hm, -0.5, 5), color=cols[plant], lw=1.8, label=f'{pname} ({len(runs)} runs)')
        ecdf(axs[1], np.maximum(pk, FLOOR), color=cols[plant], lw=1.8, label=pname)
        a = [o for o in res if o['cfg'] == 'independent' and o['armed_ever']]
        tr = np.array([o['t_reform_h'] if o['reformed'] else np.nan for o in a])
        ecdf(axs[2], np.where(np.isnan(tr), 60, tr), color=cols[plant], lw=1.8, label=f"{pname}: {int(np.sum(~np.isnan(tr)))}/{len(a)} runs")
        out[plant] = dict(n=len(runs), H_min=float(Hm.min()), h_last_min=float(hl.min()), pc_known_max=float(pk.max()),
                          n_above_target=int(np.sum(pk > 1e-6)), infeasible=int(sum(o['infeasible_plan'] for o in runs)),
                          slack_d=float(max(o['slack_d'] for o in runs)), qp_fail=int(sum(o['qp_fail'] for o in runs)),
                          reformed=int(np.sum(~np.isnan(tr))), n_armed=len(a), t_reform_med=float(np.nanmedian(tr)),
                          t_reform_p90=float(np.nanpercentile(tr, 90)), err_end_max=float(max(o['err_end'].max() for o in a)),
                          ret_switch_max=int(max(o.get('ret_switches', 0) for o in a)))
    axs[0].axvline(0, color=INK, lw=0.8); axs[0].axvline(-0.3, color=RED, lw=0.9, ls='--')
    axs[0].text(-0.29, 0.5, 'margin\n' + r'$-0.3\,\sigma$', fontsize=7.5, color=INK2)
    axs[0].set_xlabel('minimum of ' + r'$H_i$' + ' over satellites\nand armed time [' + r'$\sigma$' + ']'); axs[0].set_ylabel('fraction of runs')
    axs[0].set_title('Property 1: safe set stays invariant', fontsize=9, loc='left'); axs[0].legend(loc='lower right', fontsize=7.5)
    axs[1].axvline(1e-6, color=GREEN, lw=0.9, ls='--'); axs[1].text(1.3e-6, 0.06, 'target ' + r'$p^*=10^{-6}$', fontsize=7.5, color=INK2)
    axs[1].set_xscale('log'); axs[1].set_xlim(FLOOR, 1e-3)
    axs[1].set_xlabel('max member ' + r'$P_c$' + ' at TCA w.r.t. the\nlast CDM the controller received')
    axs[1].set_title('Property 1: collision-probability bound', fontsize=9, loc='left'); axs[1].legend(loc='upper left', fontsize=7.5)
    axs[2].set_xlabel('time after TCA until all slot errors\nstay below 20 m [h]'); axs[2].set_xlim(0, 50)
    axs[2].set_title('Property 2: return to the goal formation', fontsize=9, loc='left'); axs[2].legend(loc='lower right', fontsize=7.5)
    for a_, l in zip(axs, 'abc'):
        a_.set_ylim(0, 1.02)
        panel_label(a_, l, x=-0.12)
    fig.savefig('figures/fig10_properties.png', bbox_inches='tight')
    plt.close(fig)
    return out


def table():
    """Summary numbers for the report (JSON)."""
    T = {}
    for plant, pname in PLANTS:
        res = exp(plant)
        if res is None:
            continue
        for cfg in sorted({o['cfg'] for o in res}):
            base = 'none_compact' if 'compact' in cfg else 'none'
            for seed in sorted({o['seed'] for o in res if o['cfg'] == cfg}):
                a, b = by(res, cfg, seed), by(res, base, seed)
                ids = list(a)
                arm = [i for i in ids if a[i]['armed_ever']]
                pf = np.array([a[i]['pc_sat'].max() for i in ids]); p0 = np.array([b[i]['pc_sat'].max() for i in ids])
                psw = np.array([a[i]['pc_swarm'] for i in ids]); psw0 = np.array([b[i]['pc_swarm'] for i in ids])
                dv = np.array([1e3 * (a[i]['dv_total'].mean() - b[i]['dv_total'].mean()) for i in arm]) if arm else np.zeros(1)
                dvmax = np.array([1e3 * (a[i]['dv_total'] - b[i]['dv_total']).max() for i in arm]) if arm else np.zeros(1)
                T[f'{plant}/{cfg}/seed{seed}'] = dict(
                    n=len(ids), armed=len(arm), hi_before=int(np.sum(p0 >= 1e-4)), hi_after=int(np.sum(pf >= 1e-4)),
                    mid_before=int(np.sum(p0 > 1e-6)), mid_after=int(np.sum(pf > 1e-6)),
                    risk_sum_before=float(psw0.sum()), risk_sum_after=float(psw.sum()),
                    dv_mean=float(dv.mean()), dv_med=float(np.median(dv)), dv_p90=float(np.percentile(dv, 90)), dv_sat_max=float(dvmax.max()),
                    dv_total_mean_all=float(np.mean([1e3 * a[i]['dv_total'].mean() for i in ids])),
                    dmin=float(min(a[i]['dmin'] for i in ids)), reformed=int(sum(a[i]['reformed'] for i in arm)),
                    t_reform_med=float(np.median([a[i]['t_reform_h'] for i in arm])) if arm else 0.0,
                    slack_d=float(max(a[i]['slack_d'] for i in ids)), slack_s=float(max(a[i]['slack_s'] for i in ids)),
                    qp_solves=int(np.mean([a[i]['qp_solves'] for i in ids])), qp_fail=int(sum(a[i]['qp_fail'] for i in ids)),
                    infeasible=int(sum(a[i]['infeasible_plan'] for i in ids)), prop_g=float(1e3 * np.mean([np.mean(a[i]['prop_used']) for i in ids])),
                    pulses=float(np.mean([np.mean(a[i]['pulses']) for i in ids])))
    return T


if __name__ == '__main__':
    which = sys.argv[1:] or ['validation', 'outcomes', 'dv', 'pairwise', 'hillclimb', 'theory', 'table']
    os.makedirs('figures', exist_ok=True)
    summ = json.load(open('results/summary.json')) if os.path.exists('results/summary.json') else {}
    if 'validation' in which:
        fig_validation()
    if 'outcomes' in which:
        summ['outcomes'] = fig_outcomes()
    if 'dv' in which:
        summ['dv'] = fig_dv()
    if 'pairwise' in which:
        summ['pairwise'] = fig_pairwise()
    if 'hillclimb' in which:
        fig_hillclimb()
    if 'theory' in which:
        summ['theory'] = fig_theory()
    if 'table' in which:
        summ['table'] = table()
    json.dump(summ, open('results/summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'table'}, indent=1))
    for k, v in summ.get('table', {}).items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
