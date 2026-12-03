"""Hill-climb step 1: tune the nominal formation-tracking gains.
Metric: formation-keeping delta-v per satellite and tracking error with no debris threat
(mode 'none'), realistic navigation noise and pulsed thrusters, HCW plant."""
import sys
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, 'scripts')
from common import selected_events, run


def job(ev, pos, vel, au, ideal_nav, ideal_act, mode):
    o = run(ev, mode, 'linear', record=30, sim=dict(ideal_nav=ideal_nav, ideal_actuators=ideal_act),
            ctrl=dict(q_pos=1 / pos ** 2, q_vel=1 / vel ** 2, r_u=1 / au ** 2))
    err = o['log']['err']
    half = len(err) // 2
    return (1e3 * o['dv_total'].mean(), err[half:].max(), np.median(err[half:]), o['dmin'],
            o['pc_swarm'], o['t_reform_h'], o['err_end'].max())


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'none'
    evs = selected_events()[:8]
    grid = [(200, 0.2, 2e-5, False, False), (200, 0.2, 2e-5, True, False), (200, 0.2, 2e-5, False, True),
            (200, 0.2, 5e-6, False, False), (200, 0.2, 2e-6, False, False), (200, 0.2, 1e-6, False, False),
            (100, 0.1, 2e-6, False, False), (500, 0.5, 2e-6, False, False), (200, 0.05, 2e-6, False, False),
            (200, 1.0, 2e-6, False, False), (50, 0.05, 1e-6, False, False), (200, 0.2, 5e-7, False, False)]
    with Parallel(n_jobs=8) as par:
        for g in grid:
            res = np.array(par(delayed(job)(e, *g, mode) for e in evs))
            print('pos %5g vel %5g au %7g nav_ideal %d act_ideal %d | dv/sat %7.2f mm/s (3 d)  err max %7.1f med %6.2f m'
                  '  dmin %6.1f  maxPc %.1e reform %4.1f h err_end %.1f' % (
                      *g, res[:, 0].mean(), res[:, 1].max(), res[:, 2].mean(), res[:, 3].min(),
                      res[:, 4].max(), res[:, 5].max(), res[:, 6].max()), flush=True)
