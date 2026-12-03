"""Detailed trajectory logs of selected real events (input of the figures and videos).

usage: 07_showcase.py <plant> <event_id> <cfg-name>[,<cfg-name>...] [n_jobs]
cfg-names: none | independent | rigid | indep_nopair | none_compact | indep_compact | indep_compact_nopair
           | stab_ideal | stab_real   (formation acquisition from 150 m / 5 cm/s errors, no debris logic)
Output: results/show_<plant>_<event>_<cfg>.pkl
"""
import sys, pickle
from joblib import Parallel, delayed
sys.path.insert(0, 'scripts')
from common import selected_events, run

CFG = {
    'none': ('none', {}, 1.0, {}),
    'independent': ('independent', {}, 1.0, {}),
    'rigid': ('rigid', {}, 1.0, {}),
    'indep_nopair': ('independent', dict(pairwise=False), 1.0, {}),
    'none_compact': ('none', {}, 0.4, {}),
    'indep_compact': ('independent', {}, 0.4, {}),
    'indep_compact_nopair': ('independent', dict(pairwise=False), 0.4, {}),
    'stab_ideal': ('none', dict(r_u_ret=0.0, pairwise=False), 1.0,
                   dict(inj_pos=150.0, inj_vel=0.05, ideal_actuators=True, ideal_nav=True, lead_days=2.0, post_days=2.0)),
    'stab_real': ('none', dict(r_u_ret=0.0, pairwise=False), 1.0,
                  dict(inj_pos=150.0, inj_vel=0.05, lead_days=2.0, post_days=2.0)),
}


def one(ev, plant, name):
    mode, cc, scale, sim = CFG[name]
    o = run(ev, mode, plant, record=3, ctrl=cc, sim=sim, form_scale=scale)
    o['cfg'] = name
    o['cdms'] = ev.cdms
    pickle.dump(o, open(f'results/show_{plant}_{ev.event_id}_{name}.pkl', 'wb'))
    return (name, float(o['pc_sat'].max()), float(o['pc_slot'].max()), float(o['dmin']), float(1e3 * o['dv_total'].mean()))


if __name__ == '__main__':
    plant, eid, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
    nj = int(sys.argv[4]) if len(sys.argv) > 4 else len(names)
    pool = selected_events(plant) if plant == 'hifi' else selected_events()
    try:
        ev = next(e for e in pool if e.event_id == eid)
    except StopIteration:
        ev = next(e for e in pickle.load(open('data/kelvins/events.pkl', 'rb')) if e.event_id == eid)
    for r in Parallel(n_jobs=nj)(delayed(one)(ev, plant, nm) for nm in names):
        print(eid, plant, '%-22s pc_sat %.1e pc_slot %.1e dmin %.1f m dv %.1f mm/s' % r)
