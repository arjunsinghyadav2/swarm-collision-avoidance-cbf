"""Validate the CDM reconstruction: recompute Pc for every CDM and compare with the
ESA-provided `risk` column (log10 Pc).  Also caches the parsed events."""
import sys, pickle
import numpy as np
sys.path.insert(0, '.')
from swarmcam.kelvins import load_events
from swarmcam.conjunction import pc_foster

evs = load_events('data/kelvins/train_data.csv')
print('events kept:', len(evs), ' CDMs:', sum(len(e.cdms) for e in evs))
pickle.dump(evs, open('data/kelvins/events.pkl', 'wb'))
ours, esa = [], []
for e in evs:
    R = 0.5 * (e.t_span + e.c_span)
    for c in e.cdms:
        z = c.E @ c.rho
        ours.append(float(pc_foster(z, c.C2, R)))
        esa.append(c.risk_log10)
ours = np.log10(np.maximum(np.array(ours), 1e-30))
esa = np.array(esa)
m = (esa > -10) & (ours > -10)
d = ours[m] - esa[m]
print('CDMs with both > 1e-10:', m.sum())
print('log10 Pc difference: median %.3f, MAD %.3f, 5-95%% [%.3f, %.3f]' % (
    np.median(d), np.median(np.abs(d - np.median(d))), *np.percentile(d, [5, 95])))
print('corr:', np.corrcoef(ours[m], esa[m])[0, 1])
for R_try in ['sum', 'half']:
    pass
np.savez('results/pc_validation.npz', ours=ours, esa=esa)
