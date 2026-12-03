"""Main experiment: every real alert event x controller variants (x Monte-Carlo seeds).

usage: 06_run_experiments.py <plant: linear|hifi> [n_jobs] [n_events (0 = all)] [json ctrl overrides] [output tag]
Output: results/exp_<plant>.pkl  (list of per-run outcome dicts, keys 'cfg', 'seed' added)
"""
import sys, json, pickle, time
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, 'scripts')
from common import selected_events, run

# name, mode, ctrl overrides, formation scale, seeds
CONFIGS = [
    ('none', 'none', {}, 1.0, (0, 1)),
    ('independent', 'independent', {}, 1.0, (0, 1)),
    ('indep_nopair', 'independent', dict(pairwise=False), 1.0, (0,)),
    ('rigid', 'rigid', {}, 1.0, (0,)),
]
# linear plant only. Stress test of the inter-satellite barrier: formation shrunk to 40 % (rho = 50 / 100 m)
COMPACT = [
    ('none_compact', 'none', {}, 0.4, (0,)),
    ('indep_compact', 'independent', {}, 0.4, (0,)),
    ('indep_compact_nopair', 'independent', dict(pairwise=False), 0.4, (0,)),
    # ablation (hill-climb stage F): drop the barrier when a later CDM clears the alert
    ('indep_disarm', 'independent', dict(disarm_on_clear=True), 1.0, (0,)),
]


def job(ev, name, mode, cc, scale, seed, plant):
    o = run(ev, mode, plant, seed=seed, ctrl=cc, form_scale=scale)
    o['cfg'], o['seed'] = name, seed
    return o


if __name__ == '__main__':
    plant = sys.argv[1]
    nj = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    evs = selected_events(plant)
    if len(sys.argv) > 3 and int(sys.argv[3]) > 0:
        evs = evs[:int(sys.argv[3])]
    over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}      # applied to every configuration
    tag = sys.argv[5] if len(sys.argv) > 5 else ''
    cfgs = CONFIGS + (COMPACT if plant == 'linear' else [])
    jobs = [(e, nm, mode, dict(over, **cc), sc, s) for nm, mode, cc, sc, seeds in cfgs for s in seeds for e in evs]
    print(plant, 'events', len(evs), 'runs', len(jobs), flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=nj, verbose=1)(delayed(job)(*j, plant) for j in jobs)
    pickle.dump(res, open(f'results/exp_{plant}{tag}.pkl', 'wb'))
    print('done in %.0f s' % (time.time() - t0))
    for nm, *_ in cfgs:
        rs = [o for o in res if o['cfg'] == nm and o['seed'] == 0]
        arm = [o for o in rs if o['armed_ever']]
        pk = np.array([np.nanmax(o['pc_known']) for o in rs])
        pf = np.array([o['pc_sat'].max() for o in rs])
        print(f"{nm:22s} armed {len(arm):3d}/{len(rs)}  known-CDM Pc>=1e-4: {np.sum(pk >= 1e-4):3d} >=1e-6: {np.sum(pk > 1e-6):3d} | "
              f"final-CDM Pc>=1e-4: {np.sum(pf >= 1e-4):3d} >=1e-6: {np.sum(pf > 1e-6):3d} | dv/sat {1e3 * np.mean([o['dv_total'].mean() for o in rs]):6.1f} mm/s "
              f"dmin {min(o['dmin'] for o in rs):6.1f} m  Hmin {min([o['H_min'] for o in arm] or [np.nan]):.3f} "
              f"slack d/s {max(o['slack_d'] for o in rs):.1e}/{max(o['slack_s'] for o in rs):.1e} qpfail {sum(o['qp_fail'] for o in rs)}")
