"""Screen real events with the HIGH-FIDELITY slot ephemeris.

Candidates: all real events whose HCW pre-screen peak swarm Pc is >= 1e-6 (03_screen_events).  For each
candidate the unmanoeuvred chief + slot reference is propagated with the full force model and the
swarm-level peak collision probability is evaluated on every real CDM between 15 min and 2 days before
TCA.  Events whose peak is >= 1e-4 form the high-fidelity test set (their references are cached).
"""
import sys, os, pickle
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, 'scripts')
sys.path.insert(0, '.')
from common import get_reference
from swarmcam.constants import DAY
from swarmcam.plant import ring_formation, SimConfig, Reference
from swarmcam.spacecraft import Bus
from swarmcam.sim import screen_event


def one(ev):
    cfg, bus = SimConfig(), Bus()
    f = f'results/ref_cache/ref_{ev.event_id}_{cfg.lead_days:g}_{cfg.post_days:g}.pkl'
    if os.path.exists(f):
        ref = pickle.load(open(f, 'rb'))
    else:
        ref = Reference(ev, ring_formation(), cfg, bus)
        ref.env._msis = None
    g = ref.g_tca[:, :3].copy()
    p2 = screen_event(ev, lambda e: g, bus, 1e-4, 900.0, 2 * DAY)
    p1 = screen_event(ev, lambda e: g, bus, 1e-4, 900.0, 1 * DAY)
    if p2 >= 1e-4 and not os.path.exists(f):
        pickle.dump(ref, open(f, 'wb'))
    D = np.linalg.norm(ref.g[:, :, None, :3] - ref.g[:, None, :, :3], axis=3) + np.eye(ref.N)[None] * 1e9
    return dict(event_id=ev.event_id, peak2=p2, peak1=p1, g_tca=g, slot_dmin=float(D.min()))


if __name__ == '__main__':
    os.makedirs('results/ref_cache', exist_ok=True)
    evs = pickle.load(open('data/kelvins/events.pkl', 'rb'))
    scr = pickle.load(open('results/screen.pkl', 'rb'))
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
    cand = [e for e, p in zip(evs, scr['peak']) if p >= thr]
    print('candidates', len(cand), flush=True)
    res = Parallel(n_jobs=int(sys.argv[2]) if len(sys.argv) > 2 else 20, verbose=1)(delayed(one)(e) for e in cand)
    sel = [r['event_id'] for r in res if r['peak2'] >= 1e-4]
    pickle.dump(dict(res=res, selected=sel), open('results/screen_hifi.pkl', 'wb'))
    byid = {e.event_id: e for e in cand}
    pickle.dump([byid[i] for i in sel], open('data/kelvins/events_selected_hifi.pkl', 'wb'))
    pk = np.array([r['peak2'] for r in res])
    for t in (1e-4, 1e-5, 1e-6):
        print(f'hi-fi swarm peak Pc >= {t:g}: {np.sum(pk >= t)} of {len(res)}')
    print('min slot separation over all candidates [m]:', min(r['slot_dmin'] for r in res))
