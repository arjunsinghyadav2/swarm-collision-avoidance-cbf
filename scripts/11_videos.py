"""Simulation videos (mp4) and snapshot sheets rendered from the showcase logs.

usage: 11_videos.py dodge <plant> <event_id> <cfg> [n_frames]
       11_videos.py sheet <plant> <event_id> <cfg>                (snapshot sheet only, no video)
       11_videos.py pair  <plant> <event_id> [n_frames]           (compact formation, with / without pairwise CBF)
"""
import sys, os
import numpy as np
sys.path.insert(0, 'scripts')
from figstyle import *
import imageio_ffmpeg
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from swarmcam.conjunction import whitener, kappa_for_pc
from swarmcam.control import CtrlConfig

plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
PLANT_NAME = dict(linear='HCW plant', hifi='high-fidelity plant')
CFG_NAME = dict(independent='independent barriers + pairwise CBF', rigid='rigid formation translation', none='no avoidance')


def S(plant, eid, cfg):
    return load(f'results/show_{plant}_{eid}_{cfg}.pkl')


def ellipse_pts(C2, k, n=120):
    lam, V = np.linalg.eigh(C2)
    th = np.linspace(0, 2 * np.pi, n)
    return (V @ (np.sqrt(lam)[:, None] * k * np.stack([np.cos(th), np.sin(th)]))).T


class Scene:
    """Everything needed to draw one instant of a showcase run (shared by the video and the snapshot sheet)."""

    def __init__(self, plant, eid, cfg):
        self.plant, self.eid, self.cfg = plant, eid, cfg
        o = self.o = S(plant, eid, cfg)
        fn = f'results/show_{plant}_{eid}_none.pkl'
        self.on = load(fn) if os.path.exists(fn) and cfg != 'none' else None
        lg = self.lg = o['log']
        self.t = (lg['t'] - o['k_tca'] * o['Ts']) / 3600.0
        pc, self.zz, self.tau = pc_history(o)
        self.pcm = np.clip(np.nanmax(np.where(np.isnan(pc), -1, pc), axis=1), 1e-12, 1)
        self.pcm[self.t > 0] = np.nan
        if self.on is not None:
            pcn, _, _ = pc_history(self.on)
            self.tn = (self.on['log']['t'] - self.on['k_tca'] * self.on['Ts']) / 3600.0
            self.pcnm = np.clip(np.nanmax(np.where(np.isnan(pcn), -1, pcn), axis=1), 1e-12, 1)
            self.pcnm[self.tn > 0] = np.nan
        self.x, self.g, self.u = lg['x'], lg['g'], lg['u']
        t = self.t
        arm = o['arm_tau_h'] if np.isfinite(o['arm_tau_h']) else 12.0
        self.t0 = max(t[0], -arm - 3.0)
        self.t1 = min(t[-1], (o['t_reform_h'] + 4.0) if o['reformed'] else t[-1])
        self.k0, self.k1 = int(np.searchsorted(t, self.t0)), int(np.searchsorted(t, self.t1) - 1)
        self.kt = int(np.searchsorted(t, 0.0) - 1)
        self.dt = lg['t'][1] - lg['t'][0]
        self.dvc = np.cumsum(np.linalg.norm(self.u, axis=2), axis=0) * self.dt * 1e3
        self.trail = int(1.6 * 3600 / self.dt)
        # camera: view limits follow the swarm extent (running maximum, smoothed)
        w = 2 * self.trail + 1
        ey = np.abs(self.x[:, :, 1]).max(axis=1)
        exz = np.maximum(np.abs(self.x[:, :, 0]), np.abs(self.x[:, :, 2])).max(axis=1)
        sm = lambda a, lo: 1.12 * np.maximum(lo, gaussian_filter1d(maximum_filter1d(a, w, mode='nearest'), self.trail / 2, mode='nearest'))
        self.ylim, self.xlim = sm(ey, 700.0), sm(exz, 650.0)
        self.c_fin = o['cdms'][-1]
        self.wh = self.c_fin.w / np.linalg.norm(self.c_fin.w)
        zb = self.zz[self.k0:self.kt + 1]
        self.blim = min(4000.0, 1.15 * max(900.0, np.nanmax(np.abs(zb)) if np.isfinite(zb).any() else 900.0))
        self.kap_marg = CtrlConfig().kappa_margin
        self.tau_min = CtrlConfig().tau_min

    def state(self, k):
        t, lg = self.t, self.lg
        if t[k] < 0:
            if bool(lg['armed'][k]):
                return 'COAST THROUGH ENCOUNTER' if self.tau[k] <= self.tau_min else 'DEBRIS BARRIER ARMED'
            return 'FORMATION KEEPING'
        return 'RETURNING TO GOAL FORMATION' if lg['err'][k].max() > 20 else 'FORMATION RE-ESTABLISHED'

    def key_frames(self):
        """(k, label) for: alert/arming, mid-burn, closest approach, return."""
        t, o = self.t, self.o
        out = []
        if np.isfinite(o['arm_tau_h']):
            out.append((int(np.searchsorted(t, -o['arm_tau_h'] + 0.05)), 'alert: barrier armed'))
        else:
            out.append((self.k0, 'formation keeping'))
        un = np.linalg.norm(self.u, axis=2).max(axis=1)
        burn = np.where((un > 2e-4) & (t < 0) & (np.arange(len(t)) > out[0][0]))[0]
        if len(burn):
            out.append((int(burn[len(burn) // 2]), 'avoidance burn'))
        out.append((self.kt, 'closest approach'))
        k_ret = int(np.searchsorted(t, min(self.t1 - 0.5, max(3.0, 0.45 * self.t1))))
        out.append((min(k_ret, self.k1), 'return to goal formation'))
        return out

    def draw_scene(self, ax, k, azim=-62, fs=8, labels=True):
        x, g, u, t = self.x, self.g, self.u, self.t
        ymax, xmax = self.ylim[k], self.xlim[k]
        ax.plot([-ymax, ymax], [0, 0], [0, 0], color=GRID, lw=0.8)
        ax.plot([0, 0], [-xmax, xmax], [0, 0], color=GRID, lw=0.8)
        ax.plot([0, 0], [0, 0], [-xmax, xmax], color=GRID, lw=0.8)
        c = self.c_fin
        p0, p1 = c.rho - 1.5 * xmax * self.wh, c.rho + 1.5 * xmax * self.wh
        near = abs(t[k]) < 0.25
        ax.plot([p0[1], p1[1]], [p0[0], p1[0]], [p0[2], p1[2]], color=RED, lw=2.6 if near else 1.0, alpha=1.0 if near else 0.35)
        if near:
            ax.scatter(c.rho[1], c.rho[0], c.rho[2], marker='X', s=70, color=RED, depthshade=False)
        ka = max(k - self.trail, 0)
        for i in range(8):
            ax.plot(g[ka:k + 1, i, 1], g[ka:k + 1, i, 0], g[ka:k + 1, i, 2], color=INK2, lw=0.5, alpha=0.35)
            ax.plot(x[ka:k + 1, i, 1], x[ka:k + 1, i, 0], x[ka:k + 1, i, 2], color=SAT_COLORS[i], lw=1.2, alpha=0.9)
        ax.scatter(g[k, :, 1], g[k, :, 0], g[k, :, 2], s=26, facecolor='none', edgecolor=INK2, linewidth=1.0, depthshade=False)
        ax.scatter(x[k, :, 1], x[k, :, 0], x[k, :, 2], s=52, c=SAT_COLORS, edgecolor='white', linewidth=0.8, depthshade=False)
        un = np.linalg.norm(u[k], axis=1)
        for i in np.where(un > 1e-5)[0]:
            d = -u[k, i] / un[i] * min(1.0, 0.35 + un[i] / 1e-3)                  # plume opposite to thrust
            d = d * np.array([0.16 * xmax, 0.16 * ymax / 2.2, 0.16 * xmax])[[0, 1, 2]]
            ax.plot([x[k, i, 1], x[k, i, 1] + d[1]], [x[k, i, 0], x[k, i, 0] + d[0]], [x[k, i, 2], x[k, i, 2] + d[2]],
                    color=YELLOW, lw=3.2, solid_capstyle='round')
        ax.set_xlim(-ymax, ymax); ax.set_ylim(-xmax, xmax); ax.set_zlim(-xmax, xmax)
        ax.set_box_aspect((2.2, 1, 1))
        ax.view_init(elev=24, azim=azim)
        if labels:
            ax.set_xlabel('along-track y [m]', fontsize=fs + 1, labelpad=10); ax.set_ylabel('radial x [m]', fontsize=fs + 1, labelpad=4)
            ax.set_zlabel('cross-track z [m]', fontsize=fs + 1, labelpad=4)
        ax.tick_params(labelsize=fs)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.zaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.pane.set_facecolor('#fafafa'); a_.pane.set_edgecolor(GRID)

    def draw_bplane(self, ax, k, fs=8, title=True):
        o = self.o
        c = latest_cdm(o['cdms'], max(self.tau[k], 0.0)) or o['cdms'][0]
        if self.tau[k] <= 0:
            c = self.c_fin
        W, smin, sdet = whitener(c.C2)
        kap = kappa_for_pc(1e-6, o['R_hb'], smin, sdet) + self.kap_marg
        for kk_, al in ((3, 0.10), (2, 0.14), (1, 0.20)):
            pts = ellipse_pts(c.C2, kk_)
            ax.fill(pts[:, 0], pts[:, 1], color=RED, alpha=al, lw=0)
        pts = ellipse_pts(c.C2, kap)
        ax.plot(pts[:, 0], pts[:, 1], color=INK, lw=1.0, ls='--')
        kz = k if self.tau[k] > 0 else self.kt
        zs = -(c.rho[None, :] - o['g_tca'][:, :3]) @ c.E.T
        ax.scatter(zs[:, 0], zs[:, 1], s=26, facecolor='white', edgecolor=INK2, linewidth=1.0, zorder=3)
        ax.scatter(-self.zz[kz, :, 0], -self.zz[kz, :, 1], s=42, c=SAT_COLORS, edgecolor='white', linewidth=0.7, zorder=4)
        ax.scatter(0, 0, marker='X', s=55, color=RED, zorder=5)
        ax.set_xlim(-self.blim, self.blim); ax.set_ylim(-self.blim, self.blim); ax.set_aspect('equal')
        if title:
            ax.set_title('Encounter plane: predicted miss of each satellite\nshaded: 1-2-3 sigma of latest real CDM\ndashed: keep-out contour;  open: goal slots',
                         fontsize=fs, loc='left')
        ax.set_xlabel(r'$\xi_1$ [m]', fontsize=fs + 1); ax.set_ylabel(r'$\xi_2$ [m]', fontsize=fs + 1); ax.tick_params(labelsize=fs)

    def draw_risk(self, ax, k, fs=8):
        t = self.t
        if self.on is not None:
            ax.semilogy(self.tn, self.pcnm, color=INK2, lw=1.2, alpha=0.7, label='no avoidance')
        ax.semilogy(t[:k + 1], self.pcm[:k + 1], color=BLUE, lw=2.0, label='with CBF avoidance' if self.cfg != 'none' else 'no avoidance')
        ax.axhline(1e-4, color=RED, lw=0.8, ls='--'); ax.axhline(1e-6, color=GREEN, lw=0.8, ls='--')
        ax.axvline(t[k], color=INK, lw=0.8)
        ax.set_xlim(self.t0, max(1.0, min(self.t1, 6.0))); ax.set_ylim(1e-12, 1e-2)
        ax.set_xlabel('time to closest approach [h]', fontsize=fs + 1); ax.set_ylabel('max member ' + r'$P_c$', fontsize=fs + 1)
        ax.tick_params(labelsize=fs); ax.legend(loc='lower left', fontsize=fs)
        ax.set_title('Max member collision probability (latest real CDM)', fontsize=fs, loc='left')


def video_dodge(plant, eid, cfg, n_frames=1100):
    sc = Scene(plant, eid, cfg)
    t, lg = sc.t, sc.lg
    frames = np.unique(np.linspace(sc.k0, sc.k1, n_frames).astype(int))
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax3 = fig.add_axes([0.0, 0.03, 0.62, 0.84], projection='3d')
    axb = fig.add_axes([0.665, 0.43, 0.31, 0.375])
    axp = fig.add_axes([0.665, 0.09, 0.31, 0.24])
    out = f'videos/dodge_{plant}_{eid}_{cfg}.mp4'
    writer = FFMpegWriter(fps=30, codec='libx264', bitrate=4000, extra_args=['-pix_fmt', 'yuv420p'])
    with writer.saving(fig, out, dpi=100):
        for fi, k in enumerate(frames):
            ax3.cla(); axb.cla(); axp.cla()
            sc.draw_scene(ax3, k, azim=-62 + 10 * np.sin(2 * np.pi * fi / len(frames)), fs=8.5)
            sc.draw_bplane(axb, k, fs=8.5)
            sc.draw_risk(axp, k, fs=8.5)
            for txt in list(fig.texts):
                txt.remove()
            state = sc.state(k)
            fig.text(0.02, 0.955, f'Real ESA conjunction event {eid}   |   8-satellite swarm, {PLANT_NAME[plant]}   |   {CFG_NAME.get(cfg, cfg)}',
                     fontsize=12, fontweight='bold')
            fig.text(0.02, 0.915, f'T{"-" if t[k] < 0 else "+"}{abs(t[k]):5.2f} h    {state}', fontsize=12.5,
                     color=RED if 'ARMED' in state or 'COAST' in state else INK)
            fig.text(0.34, 0.917, f'mean dv {sc.dvc[k].mean():6.1f} mm/s    min separation {lg["dmin"][k]:5.0f} m    max slot error {lg["err"][k].max():6.0f} m',
                     fontsize=10, color=INK2)
            fig.text(0.02, 0.018, 'LVLH frame centred on the virtual chief (view follows the swarm). Filled: satellites, trails = last 1.6 h; open: goal slots; '
                     'yellow: thruster plume; red line: debris path at closest approach.', fontsize=8, color=INK2)
            writer.grab_frame()
    plt.close(fig)
    print('wrote', out, len(frames), 'frames')
    sheet(plant, eid, cfg, sc)


def sheet(plant, eid, cfg, sc=None):
    """Print-quality snapshot sheet: LVLH scene (top) and encounter plane (bottom) at four key instants."""
    sc = sc or Scene(plant, eid, cfg)
    kf = sc.key_frames()
    n = len(kf)
    fig = plt.figure(figsize=(3.3 * n, 6.5))
    for j, (k, lab) in enumerate(kf):
        ax = fig.add_axes([j / n - 0.012, 0.44, 1 / n + 0.02, 0.50], projection='3d')
        sc.draw_scene(ax, k, fs=6.5, labels=False)
        ax.tick_params(pad=-2)
        t = sc.t[k]
        fig.text((j + 0.04) / n, 0.955, f'{"abcd"[j]}', fontsize=11, fontweight='bold')
        fig.text((j + 0.11) / n, 0.955, f'T{"-" if t < 0 else "+"}{abs(t):.2f} h   {lab}', fontsize=9.5)
        fig.text((j + 0.11) / n, 0.922, f'mean ' + r'$\Delta v$' + f' {sc.dvc[k].mean():.1f} mm/s, min. sep. {sc.lg["dmin"][k]:.0f} m,\nmax slot error {sc.lg["err"][k].max():.0f} m',
                 fontsize=7.5, color=INK2, va='top')
        axb = fig.add_axes([(j + 0.2) / n, 0.07, 0.72 / n, 0.33])
        sc.draw_bplane(axb, k, fs=7, title=False)
        if j:
            axb.set_ylabel('')
    fig.text(0.012, 0.445, 'Top: chief-centred LVLH frame (axes in m: along-track, radial, cross-track; view follows the swarm), satellite trails = last 1.6 h, open circles = goal slots, '
             'yellow = thruster plume, red = debris path.\nBottom: encounter plane, zero-effort miss of every satellite against the 1-2-3 ' + r'$\sigma$'
             + ' covariance of the real CDM in force (dashed: keep-out contour).', fontsize=7.2, color=INK2, va='top')
    f = f'figures/snapshots_{plant}_{eid}_{cfg}.png'
    fig.savefig(f)
    plt.close(fig)
    print('wrote', f)


def video_pair(plant, eid, n_frames=700):
    a, b = S(plant, eid, 'indep_compact'), S(plant, eid, 'indep_compact_nopair')
    Ds = CtrlConfig().Ds
    t = (a['log']['t'] - a['k_tca'] * a['Ts']) / 3600.0
    kmin = int(np.argmin(b['log']['dmin']))
    half = int(5.0 * 3600 / (a['log']['t'][1] - a['log']['t'][0]))
    k0, k1 = max(kmin - half, 0), min(kmin + half, len(t) - 1)
    frames = np.unique(np.linspace(k0, k1, n_frames).astype(int))
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    axs = [fig.add_axes([0.05, 0.36, 0.43, 0.49]), fig.add_axes([0.54, 0.36, 0.43, 0.49])]
    axd = fig.add_axes([0.05, 0.08, 0.92, 0.2])
    out = f'videos/pairwise_{plant}_{eid}.mp4'
    writer = FFMpegWriter(fps=30, codec='libx264', bitrate=3000, extra_args=['-pix_fmt', 'yuv420p'])
    trail = int(0.5 * 3600 / (a['log']['t'][1] - a['log']['t'][0]))
    snap_done = False
    with writer.saving(fig, out, dpi=100):
        for k in frames:
            for ax, o, title in zip(axs, (a, b), ('WITH pairwise barrier (QP-coupled)', 'WITHOUT pairwise barrier')):
                ax.cla()
                x = o['log']['x']
                p = x[k, :, :3]
                D = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(8) * 1e9
                i, j = np.unravel_index(np.argmin(D), D.shape)
                c0 = 0.5 * (p[i] + p[j])
                ka = max(k - trail, 0)
                for s_ in range(8):
                    ax.plot(x[ka:k + 1, s_, 1] - c0[1], x[ka:k + 1, s_, 0] - c0[0], color=SAT_COLORS[s_], lw=1.0, alpha=0.8)
                ax.scatter(p[:, 1] - c0[1], p[:, 0] - c0[0], s=60, c=SAT_COLORS, edgecolor='white', linewidth=0.8, zorder=4)
                dd = D[i, j]
                ax.plot([p[i, 1] - c0[1], p[j, 1] - c0[1]], [p[i, 0] - c0[0], p[j, 0] - c0[0]], color=RED if dd < Ds else INK2, lw=1.6, ls='-' if dd < Ds else ':')
                ax.set_xlim(-160, 160); ax.set_ylim(-120, 120); ax.set_aspect('equal')
                ax.set_xlabel('along-track offset from closest pair [m]', fontsize=9); ax.set_ylabel('radial offset [m]', fontsize=9)
                ax.set_title(f'{title}:  closest pair {i + 1}-{j + 1} at {dd:.1f} m' + (' - VIOLATION' if dd < Ds else ''),
                             fontsize=10, loc='left', color=RED if dd < Ds else INK)
            axd.cla()
            axd.plot(t[k0:k + 1], a['log']['dmin'][k0:k + 1], color=BLUE, lw=1.8, label='with pairwise barrier')
            axd.plot(t[k0:k + 1], b['log']['dmin'][k0:k + 1], color=ORANGE, lw=1.8, label='without')
            axd.axhline(Ds, color=RED, lw=0.9, ls='--')
            axd.set_xlim(t[k0], t[k1]); axd.set_ylim(0, 1.1 * max(a['log']['dmin'][k0:k1].max(), b['log']['dmin'][k0:k1].max()))
            axd.set_xlabel('time to closest approach with the debris [h]', fontsize=9); axd.set_ylabel('min separation [m]', fontsize=9)
            axd.legend(loc='upper right', fontsize=8.5, ncol=2)
            for txt in list(fig.texts):
                txt.remove()
            fig.text(0.05, 0.945, f'Real event {eid}, compact formation (40 % scale), {PLANT_NAME[plant]}: the same debris barriers with and without the inter-satellite barrier',
                     fontsize=10.5, fontweight='bold')
            fig.text(0.05, 0.912, f'T{"-" if t[k] < 0 else "+"}{abs(t[k]):5.2f} h    safety distance {Ds:.0f} m (dashed).  Views are centred on the closest pair of each run.', fontsize=9.5, color=INK2)
            writer.grab_frame()
            if not snap_done and k >= kmin:
                fig.savefig(f'figures/snap_pairwise_{plant}_{eid}.png', dpi=130)
                snap_done = True
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    os.makedirs('videos', exist_ok=True)
    kind, plant, eid = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if kind == 'dodge':
        video_dodge(plant, eid, sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 1100)
    elif kind == 'sheet':
        sheet(plant, eid, sys.argv[4])
    else:
        video_pair(plant, eid, int(sys.argv[4]) if len(sys.argv) > 4 else 700)
