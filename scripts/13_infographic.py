"""One-page infographic ("money shot"): headline numbers, the showcase event and the all-event outcome.

usage: 13_infographic.py <plant> <event_id> [cfg]
Every number is read from results/summary.json and report/numbers.json (nothing typed by hand).
"""
import sys, os, json
import numpy as np
sys.path.insert(0, 'scripts')
from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import importlib
vid = importlib.import_module('11_videos')
figx = importlib.import_module('10_figures_exp')

FLOOR = 1e-12


def tile(fig, x, y, w, h, big, small, col=INK):
    ax = fig.add_axes([x, y, w, h]); ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.94, boxstyle='round,pad=0,rounding_size=0.06', transform=ax.transAxes,
                                facecolor='#f4f6f9', edgecolor='none'))
    ax.text(0.07, 0.70, big, fontsize=25, fontweight='bold', color=col, va='center', transform=ax.transAxes)
    ax.text(0.07, 0.09, small, fontsize=8.4, color=INK, va='bottom', transform=ax.transAxes, linespacing=1.3)


def main(plant, eid, cfg='independent'):
    summ = json.load(open('results/summary.json'))
    num = json.load(open('report/numbers.json'))
    N = num['N']
    s = num['hf' if plant == 'hifi' else 'lin']
    pname = 'high-fidelity simulation' if plant == 'hifi' else 'HCW simulation'
    fig = plt.figure(figsize=(14.0, 9.6))
    fig.text(0.03, 0.955, 'A satellite swarm that provably dodges real debris and flies back into formation', fontsize=20, fontweight='bold')
    fig.text(0.03, 0.922, f"Control-barrier-function safety filter for an 8-satellite formation, replayed against {s['n']} real ESA conjunction-alert events in a {pname} "
             "(only the satellite bus is synthetic)", fontsize=10.5, color=INK2)
    # ---------------------------------------------------------------- tiles
    w, h, y = 0.182, 0.14, 0.765
    rig = num.get('hfr' if plant == 'hifi' else 'linr', {}).get('dv_mean', float('nan'))
    tile(fig, 0.03, y, w, h, f"{N['n_events']:,}", f"real conjunction events screened\n({N['n_cdms']:,} ESA Conjunction\nData Messages)")
    tile(fig, 0.03 + 1 * (w + 0.008), y, w, h, f"{N['scr_ratio']:.0f}x", "more alerts for the swarm than for\n" + f"one satellite ({N['scr_swarm_4']} vs {N['scr_single_4']} events\nwith "
         + r'$P_c\geq10^{-4}$' + ' on a real CDM)')
    tile(fig, 0.03 + 2 * (w + 0.008), y, w, h, f"{s['hi0']} " + r'$\rightarrow$' + f" {s['hi1']}",
         'events above the ' + r'$10^{-4}$' + ' alert level\nat closest approach (barrier\n' + f"armed on {s['armed']} of {s['n']} events)", col=BLUE)
    tile(fig, 0.03 + 3 * (w + 0.008), y, w, h, f"{s['dv_mean']:.0f} mm/s", 'mean ' + r'$\Delta v$' + ' per satellite to avoid\n' + f"and return (median {s['dv_med']:.0f} mm/s;\nrigid translation: {rig:.0f} mm/s)")
    tile(fig, 0.03 + 4 * (w + 0.008), y, w, h, f"{s['dmin']:.0f} m", 'smallest inter-satellite distance\nin any run (limit 30 m); ' + f"{s['reformed']}/{s['armed']}\nformations re-formed within 48 h")
    # ---------------------------------------------------------------- showcase scene
    sc = vid.Scene(plant, eid, cfg)
    kf = dict((lab, k) for k, lab in sc.key_frames())
    k = kf.get('avoidance burn', sc.kt)
    k = sc.kt
    ax3 = fig.add_axes([-0.03, 0.185, 0.50, 0.52], projection='3d')
    sc.draw_scene(ax3, k, fs=7.5)
    o = sc.o
    fig.text(0.03, 0.722, f'Real event {eid} at closest approach', fontsize=11.5, fontweight='bold')
    fig.text(0.03, 0.682, f"debris passes at {np.linalg.norm(sc.c_fin.w) / 1e3:.1f} km/s (red). Coloured: satellites and their last orbit;\nopen circles: goal slots they left "
             f"{o['arm_tau_h']:.0f} h earlier and return to afterwards", fontsize=8.6, color=INK2, va='center')
    axb = fig.add_axes([0.505, 0.315, 0.185, 0.355])
    sc.draw_bplane(axb, k, fs=7.5, title=False)
    on = sc.on
    p0 = on['pc_sat'].max() if on is not None else np.nan
    axb.set_title('Encounter plane at closest approach\n' + r'max member $P_c$: ' + f'{p0:.0e}' + r' $\rightarrow$ ' + f"{o['pc_sat'].max():.0e}", fontsize=9, loc='left')
    fig.text(0.505, 0.255, 'shaded: 1-2-3 ' + r'$\sigma$' + ' covariance of the real CDM;\ndashed: keep-out for ' + r'$P_c\leq10^{-6}$' + '; open: slots', fontsize=7.8, color=INK2, va='top')
    # ---------------------------------------------------------------- all-event outcome (dumbbells)
    res = figx.exp(plant)
    b, a = figx.by(res, 'none'), figx.by(res, 'independent')
    ids = sorted(b, key=lambda i: -b[i]['pc_sat'].max())
    q0 = np.maximum([b[i]['pc_sat'].max() for i in ids], FLOOR); q1 = np.maximum([a[i]['pc_sat'].max() for i in ids], FLOOR)
    armed = np.array([a[i]['armed_ever'] for i in ids])
    ax = fig.add_axes([0.755, 0.315, 0.225, 0.355])
    xx = np.arange(len(ids))
    for xi, u0, u1, ar in zip(xx, q0, q1, armed):
        if ar:
            ax.plot([xi, xi], [u0, u1], color=BLUE, lw=0.9, alpha=0.5)
    ax.scatter(xx, q0, s=12, facecolor='white', edgecolor=INK2, linewidth=0.9, zorder=3, label='no avoidance')
    ax.scatter(xx[armed], q1[armed], s=13, color=BLUE, zorder=4, label='with the barrier controller')
    ax.scatter(xx[~armed], q1[~armed], s=11, color=INK2, marker='x', linewidth=0.8, zorder=4, label='never armed (no confirmed alert)')
    ax.axhline(1e-4, color=RED, lw=0.9, ls='--'); ax.axhline(1e-6, color=GREEN, lw=0.9, ls='--')
    ax.set_yscale('log'); ax.set_ylim(FLOOR / 3, 3e-2)
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]); ax.set_yticklabels([r'$\leq10^{-12}$', r'$10^{-10}$', r'$10^{-8}$', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$'])
    ax.set_xlabel(f"{len(ids)} real alert events, sorted by unmitigated risk", fontsize=8.5); ax.tick_params(labelsize=7.5)
    ax.grid(axis='x', visible=False)
    ax.set_title('Every alert event: collision probability at closest\napproach (final real CDM), before and after', fontsize=9, loc='left')
    ax.legend(loc='upper left', fontsize=7.5, bbox_to_anchor=(-0.03, -0.15), ncol=1, frameon=False)
    # ---------------------------------------------------------------- how it works strip
    axs = fig.add_axes([0.03, 0.025, 0.95, 0.135]); axs.set_axis_off(); axs.set_xlim(0, 1); axs.set_ylim(0, 1)
    steps = [('1  Real data in', 'ESA CDM: miss vector, relative\nvelocity, covariances, updated\nevery few hours'),
             ('2  Risk to geometry', 'Lemma 1: ' + r'$P_c\leq p^*$' + ' if the whitened\nmiss distance exceeds a keep-out ' + r'$\kappa$'),
             ('3  Barrier with a fuel reserve', r'$H_i=h_i+R_i$' + ': miss margin now plus what\nthe reserved thrust can still add'),
             ('4  One QP for the swarm', 'debris barriers + pairwise barriers\n+ thrust limits, closest to the\nformation-keeping LQR command'),
             ('5  Proven, then tested', 'Thm 1: safe set invariant, QP feasible\nThm 2: formation exponentially stable\n' + f"worst " + r'$H_i$' + f" in {s['th_n']} runs: {s['th_H_min']:+.2f}" + r'$\sigma$' + ' (margin 0.3' + r'$\sigma$' + ')')]
    wS = 0.188
    for j, (hd, body) in enumerate(steps):
        x0 = j * (wS + 0.015)
        axs.add_patch(FancyBboxPatch((x0, 0.0), wS, 1.0, boxstyle='round,pad=0,rounding_size=0.02', facecolor='white', edgecolor=GRID, lw=1.0))
        axs.text(x0 + 0.010, 0.80, hd, fontsize=9.5, fontweight='bold', color=BLUE, va='center')
        axs.text(x0 + 0.010, 0.36, body, fontsize=7.9, color=INK, va='center', linespacing=1.35)
        if j < len(steps) - 1:
            axs.add_patch(FancyArrowPatch((x0 + wS + 0.001, 0.5), (x0 + wS + 0.014, 0.5), arrowstyle='-|>', mutation_scale=10, color=INK2, lw=1.0))
    fig.text(0.03, 0.172, 'How it works', fontsize=11.5, fontweight='bold')
    out = f'figures/fig00_infographic_{plant}.png'
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), *(sys.argv[3:4]))
