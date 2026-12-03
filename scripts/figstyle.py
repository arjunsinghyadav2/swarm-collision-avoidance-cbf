"""Shared plotting style and small helpers for figures and videos."""
import sys
import pickle
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# categorical slots (fixed order), text inks and neutrals
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
SAT_COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#0f4a96']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'axes.edgecolor': '#b0b0b0', 'axes.linewidth': 0.8, 'axes.labelcolor': INK2, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.fontsize': 8,
    'lines.linewidth': 1.6, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'savefig.dpi': 200, 'figure.dpi': 100, 'mathtext.fontset': 'dejavusans',
})


def load(f):
    return pickle.load(open(f, 'rb'))


def panel_label(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='right', color=INK)


def cov_ellipses(ax, C2, center=(0, 0), ks=(1, 2, 3), color=RED, alpha=0.10, lw=0.8, zorder=1):
    lam, V = np.linalg.eigh(C2)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    for k in ks[::-1]:
        ax.add_patch(Ellipse(center, 2 * k * np.sqrt(lam[1]), 2 * k * np.sqrt(lam[0]), angle=ang,
                             facecolor=color, alpha=alpha, edgecolor='none', zorder=zorder))
        ax.add_patch(Ellipse(center, 2 * k * np.sqrt(lam[1]), 2 * k * np.sqrt(lam[0]), angle=ang,
                             facecolor='none', edgecolor=color, lw=lw, alpha=0.7, zorder=zorder + 0.1))


def latest_cdm(cdms, tau):
    out = None
    for c in cdms:
        if c.tau >= tau - 1e-9:
            out = c
        else:
            break
    return out


def zem_history(o):
    """Zero-effort position at TCA for every logged sample: r_ze[k,i,:] (chief RTN, metres)."""
    import sys
    sys.path.insert(0, '.')
    from swarmcam.relmotion import hcw_stm
    lg = o['log']
    tau = np.maximum(o['k_tca'] * o['Ts'] - lg['t'], 0.0)
    Phi = hcw_stm(o['n'], tau)[:, :3, :]                         # (K,3,6)
    e = lg['x'] - lg['g']
    return o['g_tca'][None, :, :3] + np.einsum('kij,knj->kni', Phi, e), tau


def pc_history(o):
    """Collision probability of every satellite as the on-board logic would evaluate it at each logged
    time: zero-effort miss against the most recent real CDM."""
    import sys
    sys.path.insert(0, '.')
    from swarmcam.conjunction import pc_foster
    r_ze, tau = zem_history(o)
    K, N = r_ze.shape[:2]
    pc = np.full((K, N), np.nan)
    zz = np.full((K, N, 2), np.nan)
    cur, E, C2 = None, None, None
    for k in range(K):
        if tau[k] <= 0:
            c = o['cdms'][-1] if cur is None else cur
        else:
            c = latest_cdm(o['cdms'], tau[k])
        if c is None:
            continue
        if c is not cur:
            cur, E, C2 = c, c.E, c.C2
        z = (cur.rho[None, :] - r_ze[k]) @ E.T
        zz[k] = z
        pc[k] = pc_foster(z, C2, o['R_hb'])
    return pc, zz, tau
