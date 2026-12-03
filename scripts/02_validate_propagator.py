"""Sanity checks of the high-fidelity propagator and of the HCW model against it.

 1. two-body energy conservation and step-size convergence of the RK4 integrator
 2. J2 secular nodal regression vs. the analytic first-order rate
 3. Sun/Moon ephemeris sanity (distance and ecliptic geometry)
 4. HCW prediction error against the high-fidelity truth for the formation used in the study
"""
import sys, pickle, time
import numpy as np
sys.path.insert(0, '.')
from swarmcam.constants import MU, RE, JN, DAY
from swarmcam.forces import Environment, accel, sun_position, moon_position
from swarmcam.plant import rk4, Reference, SimConfig, ring_formation, slots_lvlh
from swarmcam.relmotion import kep_to_cart, hcw_stm
from swarmcam.spacecraft import Bus

out = {}
a0, inc = 7000e3, np.radians(98.0)
r0, v0 = kep_to_cart(a0, 0.001, inc, 0.3, 1.2, 0.5)
env = Environment(58650.0, 100, 100, 10, use_msis=False)
tb = dict(drag=False, srp=False, third=False, tess=False, jmax=1)   # pure two-body
bc = np.array([0.0])


def run(dt, T, opts):
    r, v = r0[None].copy(), v0[None].copy()
    for _ in range(int(round(T / dt))):
        r, v = rk4(r, v, dt, env, bc, bc, None, opts)
    return r[0], v[0]


def energy(r, v):
    return 0.5 * v @ v - MU / np.linalg.norm(r)


E0 = energy(r0, v0)
ra, va = run(10.0, DAY, tb)
rb, vb = run(5.0, DAY, tb)
rc_, vc_ = run(2.5, DAY, tb)
out['energy_rel_err_10s_1day'] = abs(energy(ra, va) - E0) / abs(E0)
out['pos_err_10s_vs_2.5s_m'] = float(np.linalg.norm(ra - rc_))
out['pos_err_5s_vs_2.5s_m'] = float(np.linalg.norm(rb - rc_))
out['rk4_order'] = float(np.log2(np.linalg.norm(ra - rc_) / np.linalg.norm(rb - rc_)))


def raan(r, v):
    h = np.cross(r, v)
    return np.arctan2(h[0], -h[1])


j2 = dict(drag=False, srp=False, third=False, tess=False, jmax=2)
r, v = r0[None].copy(), v0[None].copy()
Om = [raan(r0, v0)]
for k in range(int(DAY / 10)):
    r, v = rk4(r, v, 10.0, env, bc, bc, None, j2)
    Om.append(raan(r[0], v[0]))
Om = np.unwrap(Om)
rate_num = np.polyfit(np.arange(len(Om)) * 10.0, Om, 1)[0]
n0 = np.sqrt(MU / a0 ** 3)
rate_an = -1.5 * JN[2] * (RE / (a0 * (1 - 1e-6))) ** 2 * n0 * np.cos(inc)
out['J2_raan_rate_num_deg_day'] = float(np.degrees(rate_num) * DAY)
out['J2_raan_rate_analytic_deg_day'] = float(np.degrees(rate_an) * DAY)

s, m = sun_position(58650.0), moon_position(58650.0)
out['sun_dist_AU'] = float(np.linalg.norm(s) / 1.495978707e11)
out['sun_ecl_lon_deg (expect ~84.6 on 2019-06-16)'] = float(np.degrees(np.arctan2(
    s[1] * np.cos(np.radians(23.4393)) + s[2] * np.sin(np.radians(23.4393)), s[0])) % 360)
out['moon_dist_km'] = float(np.linalg.norm(m) / 1e3)

# 4. HCW vs truth for a real event
evs = pickle.load(open('data/kelvins/events.pkl', 'rb'))
ev = next(e for e in evs if e.mission_id == 6)
cfg, bus, form = SimConfig(), Bus(), ring_formation()
t0 = time.time()
ref = Reference(ev, form, cfg, bus)
out['reference_build_s'] = time.time() - t0
out['event'] = dict(id=ev.event_id, mission=ev.mission_id, alt_km=(ev.sma - RE) / 1e3,
                    rho_kg_m3=float(ref.dens[0, 0]), H_km=float(ref.dens[0, 2] / 1e3), n_eff=ref.n,
                    n_kepler=ev.n)
for hrs in (1.6, 6, 24, 48):
    k = int(hrs * 3600 / cfg.Ts)
    pred = ref.g[0] @ hcw_stm(ref.n, k * cfg.Ts).T
    err = np.linalg.norm(pred[:, :3] - ref.g[k, :, :3], axis=1)
    out[f'hcw_slot_prediction_error_m_after_{hrs}h (mean,max)'] = [float(err.mean()), float(err.max())]
# first-order check of deviation dynamics: perturb one slot by a 5 cm/s along-track burn
for k, val in out.items():
    print(k, ':', val)
pickle.dump(out, open('results/propagator_validation.pkl', 'wb'))
