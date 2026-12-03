"""Screen all real events: which ones raise a swarm-level alert (any member Pc >= p_alert)
at any real CDM between tau_min and 2 days before TCA?  Linear (HCW) slot geometry."""
import sys, pickle
import numpy as np
sys.path.insert(0, '.')
from swarmcam.constants import DAY
from swarmcam.plant import ring_formation, slots_lvlh, SimConfig
from swarmcam.spacecraft import Bus
from swarmcam.sim import screen_event

evs = pickle.load(open('data/kelvins/events.pkl', 'rb'))
cfg, bus, form = SimConfig(), Bus(), ring_formation()


def tca_pos(ev):
    tau0 = min(cfg.lead_days * DAY, np.floor(ev.cdms[0].tau / cfg.Ts) * cfg.Ts)
    return slots_lvlh(form, ev.n, tau0)[:, :3]


pk = np.array([screen_event(e, tca_pos, bus, 1e-4, 900.0) for e in evs])
single = np.array([max([10 ** c.risk_log10 for c in e.cdms if 900 <= c.tau <= 2 * DAY] or [0]) for e in evs])
for thr in (1e-4, 1e-5, 1e-6):
    print(f'swarm peak Pc >= {thr:g}: {np.sum(pk >= thr)}   | ESA single-satellite risk >= {thr:g}: {np.sum(single >= thr)}')
sel = [e.event_id for e, p in zip(evs, pk) if p >= 1e-4]
pickle.dump(dict(peak=pk, single=single, ids=[e.event_id for e in evs], selected=sel),
            open('results/screen.pkl', 'wb'))
print('selected', len(sel))
