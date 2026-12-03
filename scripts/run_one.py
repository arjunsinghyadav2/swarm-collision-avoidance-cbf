"""Run one event with one controller variant and print the key metrics.
usage: run_one.py <event_id> <mode: none|independent|rigid> <plant: linear|hifi> [key=value ...]"""
import sys, pickle, time
import numpy as np
sys.path.insert(0, '.')
from swarmcam.plant import ring_formation, SimConfig, LinearPlant, HiFiPlant, Reference
from swarmcam.spacecraft import Bus
from swarmcam.control import CtrlConfig
from swarmcam.sim import run_event


def make(ev, mode, plant_kind, seed=0, ref=None, cfg=None, bus=None, **kw):
    cfg = cfg or SimConfig()
    bus = bus or Bus()
    form = ring_formation()
    cc = CtrlConfig(mode=mode)
    for k, v in kw.items():
        setattr(cc, k, type(getattr(cc, k))(v))
    rng = np.random.default_rng(seed)
    if plant_kind == 'linear':
        plant = LinearPlant(ev, form, cfg, bus, rng)
    else:
        ref = ref or Reference(ev, form, cfg, bus)
        plant = HiFiPlant(ev, ref, cfg, bus, rng)
    return plant, cc, bus, rng


def summarize(o):
    return (f"{o['mode']:11s} {o['plant']:6s} armed={o['armed_ever']!s:5} arm_tau={o['arm_tau_h']:5.1f}h "
            f"Pc_swarm {o['pc_swarm_slot']:.1e} -> {o['pc_swarm']:.1e}  maxPc {o['pc_sat'].max():.1e} "
            f"dv pre/post {1e3 * o['dv_pre'].mean():6.1f}/{1e3 * o['dv_post'].mean():6.1f} mm/s (max tot {1e3 * o['dv_total'].max():6.1f}) "
            f"dmin {o['dmin']:6.1f} m  err_end {o['err_end'].max():6.1f} m  reform {o['t_reform_h']:4.1f} h "
            f"qp {o['qp_solves']} slack d/s {o['slack_d']:.2g}/{o['slack_s']:.2g} plans {o['n_plans']} infeas {o['infeasible_plan']}")


if __name__ == '__main__':
    evs = {e.event_id: e for e in pickle.load(open('data/kelvins/events.pkl', 'rb'))}
    ev = evs[int(sys.argv[1])]
    kw = dict(a.split('=') for a in sys.argv[4:])
    t0 = time.time()
    plant, cc, bus, rng = make(ev, sys.argv[2], sys.argv[3], **kw)
    o = run_event(ev, plant, cc, bus, rng)
    print(summarize(o), ' [%.1fs]' % (time.time() - t0))
