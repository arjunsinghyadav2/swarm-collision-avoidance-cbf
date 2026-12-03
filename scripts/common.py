"""Shared helpers for experiment scripts: small event cache and a parallel runner."""
import os, sys, pickle
import numpy as np
sys.path.insert(0, '.')
from swarmcam.plant import ring_formation, SimConfig, LinearPlant, HiFiPlant, Reference
from swarmcam.spacecraft import Bus
from swarmcam.control import CtrlConfig
from swarmcam.sim import run_event

SEL = 'data/kelvins/events_selected.pkl'


def selected_events(plant='linear'):
    """The real events on which the unmanoeuvred swarm raises an alert (see 03_screen_events)."""
    if not os.path.exists(SEL):
        evs = {e.event_id: e for e in pickle.load(open('data/kelvins/events.pkl', 'rb'))}
        ids = pickle.load(open('results/screen.pkl', 'rb'))['selected']
        pickle.dump([evs[i] for i in ids], open(SEL, 'wb'))
    if plant == 'hifi':
        return pickle.load(open('data/kelvins/events_selected_hifi.pkl', 'rb'))
    return pickle.load(open(SEL, 'rb'))


def run(ev, mode, plant_kind='linear', seed=0, record=0, sim=None, ctrl=None, ref=None, bus=None,
        strip_log=False, form_scale=1.0, events_file=None):
    """One closed-loop run.  sim / ctrl: dicts of overrides for SimConfig / CtrlConfig."""
    cfg = SimConfig(**(sim or {}))
    bus = bus or Bus()
    form = ring_formation(form_scale)
    cc = CtrlConfig(mode=mode, **(ctrl or {}))
    rng = np.random.default_rng(seed + 1000 * ev.event_id)
    if plant_kind == 'linear':
        plant = LinearPlant(ev, form, cfg, bus, rng)
    else:
        ref = ref or get_reference(ev, cfg, bus)
        plant = HiFiPlant(ev, ref, cfg, bus, rng)
    return run_event(ev, plant, cc, bus, rng, record=record)


def get_reference(ev, cfg=None, bus=None, cache_dir='results/ref_cache'):
    """High-fidelity unmanoeuvred reference (chief + slots), cached on disk."""
    cfg, bus = cfg or SimConfig(), bus or Bus()
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f'ref_{ev.event_id}_{cfg.lead_days:g}_{cfg.post_days:g}.pkl')
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    ref = Reference(ev, ring_formation(), cfg, bus)
    ref.env._msis = None
    pickle.dump(ref, open(f, 'wb'))
    return ref
