"""Event-level figures (geometry diagram, time histories, encounter-plane views, stability demo).

usage: 10_figures_event.py <plant> <event_id> [which ...]     which in: geometry timeline bplane stability
"""
import sys, os
import numpy as np
sys.path.insert(0, 'scripts')
from figstyle import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa
from swarmcam.plant import ring_formation, slots_lvlh
from swarmcam.conjunction import whitener, kappa_for_pc
from swarmcam.control import CtrlConfig, lqr_gain
from swarmcam.relmotion import hcw_matrices
from scipy.linalg import eigvalsh

PLANT_NAME = dict(linear='HCW plant', hifi='high-fidelity plant')


def S(plant, eid, cfg):
    return load(f'results/show_{plant}_{eid}_{cfg}.pkl')


def kappa_ellipse(ax, C2, kappa, **kw):
    lam, V = np.linalg.eigh(C2)
    th = np.linspace(0, 2 * np.pi, 400)
    pts = (V @ (np.sqrt(lam)[:, None] * kappa * np.stack([np.cos(th), np.sin(th)]))).T
    ax.plot(pts[:, 0], pts[:, 1], **kw)


def hours(o):
    return (o['log']['t'] - o['k_tca'] * o['Ts']) / 3600.0


# ------------------------------------------------------------------------------------------ fig 1
def fig_geometry(plant, eid):
    o = S(plant, eid, 'independent')
    c = o['cdms'][-1]
    n = o['n']
    form = ring_formation()
    fig = plt.figure(figsize=(11.5, 5.0))
    ax = fig.add_axes([0.0, 0.02, 0.50, 0.93], projection='3d')
    # slot trajectories over the last orbit before TCA and slot positions at TCA, as simulated
    lt = o['log']['t'] - o['k_tca'] * o['Ts']
    m = (lt >= -2 * np.pi / n) & (lt <= 0)
    tr = o['log']['g'][m][:, :, :3]                                        # (T,N,3)
    for i in (0, 4):
        ax.plot(tr[:, i, 1], tr[:, i, 0], tr[:, i, 2], color=INK2, lw=1.0, alpha=0.8)
    g = o['g_tca'][:, :3]
    for i in range(8):
        ax.scatter(g[i, 1], g[i, 0], g[i, 2], s=46, color=SAT_COLORS[i], edgecolor='white', linewidth=1.0,
                   depthshade=False, zorder=5)
        ax.text(g[i, 1], g[i, 0], g[i, 2] + 45, f'{i + 1}', fontsize=8, ha='center', color=INK)
    ax.scatter([0], [0], [0], marker='+', s=90, color=INK, linewidth=1.5)
    L = 560
    for vec, lab in (((0, L, 0), 'x  radial (R)'), ((L, 0, 0), 'y  along-track (T)'), ((0, 0, L), 'z  cross-track (N)')):
        ax.quiver(0, 0, 0, *vec, color=INK, lw=1.0, arrow_length_ratio=0.07)
        ax.text(vec[0] * 1.08, vec[1] * 1.08, vec[2] * 1.08, lab, fontsize=8, color=INK)
    # debris relative path through rho_d along w
    wh = c.w / np.linalg.norm(c.w)
    p0, p1 = c.rho - 750 * wh, c.rho + 750 * wh
    ax.plot([p0[1], p1[1]], [p0[0], p1[0]], [p0[2], p1[2]], color=RED, lw=2.0)
    ax.quiver(p0[1], p0[0], p0[2], 300 * wh[1], 300 * wh[0], 300 * wh[2], color=RED, lw=2.0, arrow_length_ratio=0.35)
    ax.scatter(c.rho[1], c.rho[0], c.rho[2], s=40, color=RED, marker='X', depthshade=False)
    ax.text(p1[1], p1[0], p1[2] + 50, 'debris, relative velocity ' + r'$w$' + f'\n({np.linalg.norm(c.w) / 1e3:.1f} km/s)', fontsize=8,
            color=INK, ha='center')
    ax.text(g[6, 1] - 40, g[6, 0], g[6, 2] + 100, 'goal slot ' + r'$g_7(t)$', fontsize=8, color=INK, ha='center')
    ax.set_xlim(-620, 620); ax.set_ylim(-620, 620); ax.set_zlim(-620, 620)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.text2D(0.03, 0.96, 'a', transform=ax.transAxes, fontsize=11, fontweight='bold')
    ax.text2D(0.08, 0.96, 'Goal formation in the chief LVLH frame (geometry of real event %d at TCA)' % eid,
              transform=ax.transAxes, fontsize=9)
    ax.text2D(0.08, 0.905, 'two concentric passive relative orbits: slots 1-4 on 250 m x 125 m, slots 5-8 on 500 m x 250 m',
              transform=ax.transAxes, fontsize=7.5, color=INK2)
    ax.text2D(0.08, 0.15, '+', transform=ax.transAxes, fontsize=12, fontweight='bold', color=INK, va='center')
    ax.text2D(0.105, 0.15, 'virtual chief on the ESA target orbit = origin of the LVLH frame', transform=ax.transAxes, fontsize=8, va='center')
    ax.scatter([], [], [])
    ax.text2D(0.08, 0.105, 'X', transform=ax.transAxes, fontsize=10, fontweight='bold', color=RED, va='center')
    ax.text2D(0.105, 0.105, 'debris at the time of closest approach (TCA), position ' + r'$\rho_d$' + ' from the real CDM', transform=ax.transAxes, fontsize=8, va='center')

    # ---- (b) encounter plane
    ax = fig.add_axes([0.57, 0.11, 0.41, 0.76])
    C2 = c.C2
    W, smin, sdet = whitener(C2)
    kap = kappa_for_pc(1e-6, o['R_hb'], smin, sdet) + CtrlConfig().kappa_margin
    cov_ellipses(ax, C2)
    kappa_ellipse(ax, C2, kap, color=INK, lw=1.0, ls='--')
    s_slot, s_sat = -o['z_slot'], -o['z_sat']
    i = int(np.argmax(o['pc_slot']))
    for j in range(8):
        ax.scatter(*s_slot[j], s=42, facecolor='white', edgecolor=SAT_COLORS[j], linewidth=1.6, zorder=4)
    ax.scatter(*s_sat[i], s=46, color=SAT_COLORS[i], edgecolor='white', linewidth=1.0, zorder=5)
    ax.annotate('', xy=s_sat[i], xytext=s_slot[i], arrowprops=dict(arrowstyle='-|>', color=SAT_COLORS[i], lw=1.4), zorder=4)
    # tangent half-space for satellite i
    zeta = W @ (-s_sat[i])
    nu = zeta / np.linalg.norm(zeta)
    nvec = -(W @ nu)                                   # boundary {s : nvec . s = kappa}
    s0 = nvec * kap / (nvec @ nvec)
    tdir = np.array([-nvec[1], nvec[0]]) / np.linalg.norm(nvec)
    ln = np.stack([s0 - 2500 * tdir, s0 + 2500 * tdir])
    ax.plot(ln[:, 0], ln[:, 1], color=INK, lw=1.3)
    nn = nvec / np.linalg.norm(nvec)
    ax.annotate('', xy=s0 + 170 * nn, xytext=s0, arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.2))
    ax.text(*(s0 + 205 * nn), r'$\nu_i$', fontsize=10, ha='center', va='center')
    lim = max(1300.0, 1.25 * np.abs(np.r_[s_slot.ravel(), s_sat[i]]).max())
    far = s0 + 0.55 * lim * nn
    ax.text(*far, 'safe side\n' + r'$h_i=\nu_i^{\top}\zeta_i-\kappa\geq 0$', fontsize=8.5, ha='center', va='center')
    ax.scatter(0, 0, marker='X', s=50, color=RED, zorder=6)
    hd = [Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, mew=1.5, ms=6, label='goal slots (zero-effort miss)'),
          Line2D([], [], marker='o', ls='', color=SAT_COLORS[i], ms=6, label=f'satellite {i + 1} after avoidance'),
          Line2D([], [], marker='X', ls='', color=RED, ms=7, label='debris (secondary object)'),
          Patch(facecolor=RED, alpha=0.25, edgecolor=RED, label='1, 2, 3 ' + r'$\sigma$' + ' of covariance ' + r'$C$'),
          Line2D([], [], color=INK, ls='--', lw=1.0, label='Mahalanobis keep-out ' + r'$d_M=\kappa$'),
          Line2D([], [], color=INK, lw=1.3, label='barrier boundary ' + r'$h_i=0$')]
    ax.legend(handles=hd, loc='upper left', fontsize=7.5, frameon=True, facecolor='white', edgecolor=GRID, framealpha=0.95)
    ax.set_aspect('equal')
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel('encounter-plane axis ' + r'$\xi_1$' + ' (radial projection) [m]')
    ax.set_ylabel('encounter-plane axis ' + r'$\xi_2$' + ' [m]')
    ax.set_title('Encounter (B-) plane of the last real CDM, debris-centred', fontsize=9, loc='left')
    panel_label(ax, 'b', x=-0.08, y=1.02)
    fig.savefig('figures/fig01_geometry.png')
    plt.close(fig)


# ------------------------------------------------------------------------------------------ fig 3
def fig_timeline(plant, eid):
    oi, on = S(plant, eid, 'independent'), S(plant, eid, 'none')
    t, tn = hours(oi), hours(on)
    pci, _, _ = pc_history(oi)
    pcn, _, _ = pc_history(on)
    pci[t > 0] = np.nan
    pcn[tn > 0] = np.nan
    lg = oi['log']
    fig, axs = plt.subplots(5, 1, figsize=(7.6, 8.9), sharex=True, gridspec_kw=dict(hspace=0.3, height_ratios=[1.2, 1.2, 1, 1, 1]))
    x0, x1 = max(t[0] - 0.5, -(oi['arm_tau_h'] + 6)), min(t[-1], 48.0)
    ax = axs[0]
    ax.semilogy(tn, np.clip(np.nanmax(pcn, axis=1), 1e-12, 1), color=INK2, lw=1.6, label='no avoidance')
    ax.semilogy(t, np.clip(np.nanmax(pci, axis=1), 1e-12, 1), color=BLUE, lw=1.8, label='CBF avoidance')
    ax.axhline(1e-4, color=RED, lw=0.9, ls='--'); ax.text(x1, 1.25e-4, 'alert  ' + r'$10^{-4}$', ha='right', fontsize=7.5, color=INK2)
    ax.axhline(1e-6, color=GREEN, lw=0.9, ls='--'); ax.text(x1, 1.25e-6, 'target  ' + r'$10^{-6}$', ha='right', fontsize=7.5, color=INK2)
    for c in oi['cdms']:
        if -c.tau / 3600 >= x0:
            ax.axvline(-c.tau / 3600, color=INK2, lw=0.6, ls=':')
            ax.plot(-c.tau / 3600, 2.5e-12, marker='^', ms=5, color=INK2, clip_on=False)
    ax.set_ylim(1e-12, 1e-2)
    ax.set_ylabel('max member ' + r'$P_c$')
    ax.legend(loc='lower right', ncol=1, bbox_to_anchor=(1.0, 0.05))
    ax.set_title(f'Real event {eid}, {PLANT_NAME[plant]}.  Triangles: arrival of real CDMs;  t = 0: closest approach',
                 fontsize=8.5, loc='left')
    ax = axs[1]
    arm = lg['armed'].astype(bool)
    for i in range(8):
        ax.plot(t, np.where(arm, lg['h'][:, i], np.nan), color=SAT_COLORS[i], lw=1.3, label=f'{i + 1}')
    Hm = np.where(arm, np.nanmin(np.where(np.isnan(lg['H']), np.inf, lg['H']), axis=1), np.nan)
    ax.plot(t, np.minimum(Hm, 250.0), color=INK, lw=1.3, ls='--', label=r'$\min_i H_i$')
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_yscale('symlog', linthresh=1.0, linscale=1.0)
    ax.set_ylim(-10, 300)
    ax.set_yticks([-10, -1, 0, 1, 10, 100])
    ax.set_ylabel('barriers ' + r'$h_i$, $H_i$ [$\sigma$]')
    ax.legend(loc='lower center', ncol=9, columnspacing=0.9, handlelength=1.3, bbox_to_anchor=(0.5, 0.97),
              title='satellite (same colours in all panels)', title_fontsize=7.5)
    ax = axs[2]
    dvc = np.cumsum(np.linalg.norm(lg['u'], axis=2), axis=0) * (t[1] - t[0]) * 3600 * 1e3
    dvc = dvc - dvc[np.searchsorted(t, x0)]                        # counted from the left edge of the plot
    dvn = np.cumsum(np.linalg.norm(on['log']['u'], axis=2), axis=0).mean(axis=1) * (tn[1] - tn[0]) * 3600 * 1e3
    dvn = dvn - dvn[np.searchsorted(tn, x0)]
    for i in range(8):
        ax.plot(t, dvc[:, i], color=SAT_COLORS[i], lw=1.3)
    ax.plot(tn, dvn, color=INK, lw=1.2, ls='--', label='no avoidance (mean of 8):\nstation keeping only')
    ax.legend(loc='upper left', fontsize=7.5)
    ax.set_ylim(0, None)
    ax.set_ylabel(r'$\Delta v$' + ' since %.0f h [mm/s]' % x0)
    ax = axs[3]
    for i in range(8):
        ax.semilogy(t, np.maximum(lg['err'][:, i], 0.1), color=SAT_COLORS[i], lw=1.2)
    ax.axhline(20, color=INK2, lw=0.8, ls='--'); ax.text(x1, 23, 're-formed (< 20 m)', ha='right', fontsize=7.5, color=INK2)
    ax.set_ylabel('slot error ' + r'$\|e_{r,i}\|$' + ' [m]')
    ax = axs[4]
    ax.plot(t, lg['dmin'], color=BLUE, lw=1.6, label='CBF avoidance')
    ax.plot(tn, on['log']['dmin'], color=INK2, lw=1.2, label='no avoidance')
    Ds = CtrlConfig().Ds
    ax.axhline(Ds, color=RED, lw=0.9, ls='--'); ax.text(x1, Ds + 6, 'safety distance ' + r'$D_s$' + ' = 30 m', ha='right', fontsize=7.5, color=INK2)
    ax.set_ylim(0, 1.3 * max(lg['dmin'].max(), on['log']['dmin'].max()))
    ax.set_ylabel('min. separation [m]')
    ax.legend(loc='upper right', ncol=2)
    ax.set_xlabel('time relative to closest approach [h]')
    for ax, lab in zip(axs, 'abcde'):
        ax.set_xlim(x0, x1)
        ax.axvline(0, color=RED, lw=0.8)
        panel_label(ax, lab, x=-0.105, y=0.98)
    fig.align_ylabels(axs)
    fig.savefig(f'figures/fig03_timeline_{plant}_{eid}.png', bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------------------------------ fig 4
def fig_bplane(plant, eid):
    cfgs = [('none', 'No avoidance'), ('independent', 'Independent barriers + pairwise CBF'), ('rigid', 'Rigid formation translation')]
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.06))
    lim = 0
    runs = [S(plant, eid, c) for c, _ in cfgs]
    for o in runs:
        lim = max(lim, 1.12 * np.abs(np.r_[o['z_slot'].ravel(), o['z_sat'].ravel()]).max())
    for ax, o, (cn, title) in zip(axs, runs, cfgs):
        c = o['cdms'][-1]
        W, smin, sdet = whitener(c.C2)
        kap = kappa_for_pc(1e-6, o['R_hb'], smin, sdet)
        cov_ellipses(ax, c.C2)
        kappa_ellipse(ax, c.C2, kap, color=INK, lw=1.0, ls='--')
        ss, sa = -o['z_slot'], -o['z_sat']
        for j in range(8):
            ax.scatter(*ss[j], s=34, facecolor='white', edgecolor=SAT_COLORS[j], linewidth=1.5, zorder=4)
            if cn != 'none':
                ax.plot([ss[j][0], sa[j][0]], [ss[j][1], sa[j][1]], color=SAT_COLORS[j], lw=1.0, alpha=0.8, zorder=3)
            ax.scatter(*sa[j], s=40, color=SAT_COLORS[j], edgecolor='white', linewidth=0.9, zorder=5)
            ax.text(sa[j][0] + 0.03 * lim, sa[j][1] + 0.02 * lim, f'{j + 1}', fontsize=7.5, color=INK)
        ax.scatter(0, 0, marker='X', s=46, color=RED, zorder=6)
        ax.set_aspect('equal'); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(title, fontsize=9.5, loc='left')
        dv = 1e3 * (o['dv_total'].mean() - runs[0]['dv_total'].mean())
        txt = f"swarm $P_c$ = {o['pc_swarm']:.1e};  max member $P_c$ = {o['pc_sat'].max():.1e}"
        if cn != 'none':
            txt += f"\navoidance + return $\\Delta v$ = {dv:.0f} mm/s per satellite\nminimum separation {o['dmin']:.0f} m"
        ax.text(0.0, -0.17, txt, transform=ax.transAxes, fontsize=8.5, va='top')
        ax.set_xlabel(r'$\xi_1$ [m]')
    axs[0].set_ylabel(r'$\xi_2$ [m]')
    fig.suptitle(f'Real event {eid} in the encounter plane of its final CDM ({PLANT_NAME[plant]}).  Open circles: unmanoeuvred goal slots; '
                 'filled: satellites at closest approach; red X: debris;\nshaded: 1-2-3 ' + r'$\sigma$' + ' combined covariance; '
                 'dashed: Mahalanobis keep-out for ' + r'$P_c \leq 10^{-6}$', fontsize=8.5, x=0.125, ha='left', y=0.99)
    fig.savefig(f'figures/fig04_bplane_{plant}_{eid}.png', bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------------------------------ fig 8
def fig_stability(eid):
    cfg = CtrlConfig()
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.24))
    series = [('linear', 'stab_ideal', 'HCW plant, ideal actuators and navigation', BLUE),
              ('linear', 'stab_real', 'HCW plant, pulsed thrusters + navigation filter', ORANGE),
              ('hifi', 'stab_real', 'high-fidelity plant, pulsed thrusters + navigation filter', AQUA)]
    mu = rate = None
    for plant, name, lab, col in series:
        f = f'results/show_{plant}_{eid}_{name}.pkl'
        if not os.path.exists(f):
            continue
        o = load(f)
        lg = o['log']
        t = lg['t'] / 3600
        axs[0].semilogy(t, lg['V'] / lg['V'][0], color=col, lw=1.7, label=lab)
        axs[1].semilogy(t, np.linalg.norm(lg['err'], axis=1) / np.sqrt(8), color=col, lw=1.4, label=lab)
        if mu is None:
            K, P, Q, R = lqr_gain(o['n'], cfg.q_pos, cfg.q_vel, cfg.r_u)
            mu = eigvalsh(Q + K.T @ R @ K, P).min()     # V' <= -mu V,  mu = lambda_min(P^-1 (Q + P B R^-1 B' P))  (c = 1, M = I)
            A_, B_ = hcw_matrices(o['n'])
            rate = -np.linalg.eigvals(A_ - B_ @ K).real.max()
            tt = np.linspace(0, t[-1], 50)
    if mu is not None:
        axs[0].semilogy(tt, np.exp(-mu * tt * 3600), color=INK, lw=1.0, ls='--', label='guaranteed envelope ' + r'$e^{-\mu t}$' + ' (Theorem 2)')
    axs[0].set_ylabel('Lyapunov function ' + r'$V(t)/V(0)$'); axs[0].set_xlabel('time [h]')
    axs[1].set_ylabel('RMS distance from goal slot [m]'); axs[1].set_xlabel('time [h]')
    axs[0].legend(loc='lower left', fontsize=7.5)
    axs[0].set_title('Formation acquisition from 150 m / 5 cm/s (1' + r'$\sigma$' + ') slot errors', fontsize=9, loc='left')
    axs[1].set_title('Position error of the swarm', fontsize=9, loc='left')
    panel_label(axs[0], 'a', x=-0.1); panel_label(axs[1], 'b', x=-0.1)
    fig.savefig('figures/fig08_stability.png', bbox_inches='tight')
    plt.close(fig)
    return mu, rate


if __name__ == '__main__':
    plant, eid = sys.argv[1], int(sys.argv[2])
    which = sys.argv[3:] or ['geometry', 'timeline', 'bplane', 'stability']
    os.makedirs('figures', exist_ok=True)
    if 'geometry' in which:
        fig_geometry(plant, eid)
    if 'timeline' in which:
        fig_timeline(plant, eid)
    if 'bplane' in which:
        fig_bplane(plant, eid)
    if 'stability' in which:
        print('mu, slowest-mode rate [1/s]:', fig_stability(eid))
