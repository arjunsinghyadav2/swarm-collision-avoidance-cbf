"""Loader for the ESA Kelvins Collision Avoidance Challenge CDM data set.

Data: https://kelvins.esa.int/collision-avoidance-challenge/data/  (Uriot et al. 2022).
Each event is a time series of real Conjunction Data Messages (CDMs) for an ESA LEO
satellite ("target") and a catalogued object ("chaser").
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from .constants import MU, DAY
from .conjunction import cov_from_sigmas, chaser_rtn_in_target_rtn, bplane_basis


@dataclass
class CDM:
    tau: float            # seconds from CDM creation to TCA
    rho: np.ndarray       # chaser - target position at TCA, target RTN [m]
    w: np.ndarray         # chaser - target velocity at TCA, target RTN [m/s]
    C3: np.ndarray        # combined 3x3 position covariance, target RTN [m^2]
    Ct: np.ndarray
    Cc: np.ndarray        # chaser covariance rotated into target RTN
    risk_log10: float     # ESA-computed log10 Pc
    max_risk_log10: float

    @property
    def E(self):
        return bplane_basis(self.w)

    @property
    def C2(self):
        E = self.E
        return E @ self.C3 @ E.T


@dataclass
class Event:
    event_id: int
    mission_id: int
    sma: float
    ecc: float
    inc: float
    lat: float
    t_span: float
    c_span: float
    c_type: str
    f10: float
    f3m: float
    ap: float
    cdms: list = field(default_factory=list)   # sorted by decreasing tau

    @property
    def n(self):
        return float(np.sqrt(MU / self.sma ** 3))

    def latest(self, tau):
        """Most recent CDM available at time-to-go tau (None if none issued yet)."""
        out = None
        for c in self.cdms:
            if c.tau >= tau - 1e-9:
                out = c
            else:
                break
        return out

    @property
    def final(self):
        return self.cdms[-1]


def load_events(csv_path, max_final_tau_days=1.0, min_cdms=3, min_rel_speed=1000.0,
                horizon_days=7.0):
    df = pd.read_csv(csv_path)
    df = df.sort_values(['event_id', 'time_to_tca'], ascending=[True, False])
    need = ['relative_position_r', 'relative_velocity_t', 'c_sigma_r', 'c_sigma_t', 'c_sigma_n',
            'c_ct_r', 'c_cn_r', 'c_cn_t', 't_sigma_r', 't_ct_r', 't_cn_r', 't_cn_t', 't_j2k_sma']
    df = df.dropna(subset=need)
    events = []
    for eid, g in df.groupby('event_id', sort=True):
        g = g[(g.time_to_tca <= horizon_days) & (g.time_to_tca > 0.0)]
        if len(g) < min_cdms or g.time_to_tca.iloc[-1] > max_final_tau_days:
            continue
        if g.relative_speed.iloc[-1] < min_rel_speed:
            continue
        last = g.iloc[-1]
        sma = float(last.t_j2k_sma) * 1e3
        v_t = np.sqrt(MU / sma)
        f10 = float(np.nanmedian(g.F10)) if g.F10.notna().any() else 100.0
        f3m = float(np.nanmedian(g.F3M)) if g.F3M.notna().any() else f10
        ap = float(np.nanmedian(g.AP)) if g.AP.notna().any() else 10.0
        ev = Event(int(eid), int(last.mission_id), sma, float(last.t_j2k_ecc),
                   np.radians(float(last.t_j2k_inc)), np.radians(float(last.geocentric_latitude)),
                   float(last.t_span), float(last.c_span), str(last.c_object_type), f10, f3m, ap)
        for row in g.itertuples(index=False):
            rho = np.array([row.relative_position_r, row.relative_position_t, row.relative_position_n], float)
            w = np.array([row.relative_velocity_r, row.relative_velocity_t, row.relative_velocity_n], float)
            Ct = cov_from_sigmas(row.t_sigma_r, row.t_sigma_t, row.t_sigma_n, row.t_ct_r, row.t_cn_r, row.t_cn_t)
            Cc_own = cov_from_sigmas(row.c_sigma_r, row.c_sigma_t, row.c_sigma_n, row.c_ct_r, row.c_cn_r, row.c_cn_t)
            Q = chaser_rtn_in_target_rtn(v_t, w)
            Cc = Q.T @ Cc_own @ Q
            ev.cdms.append(CDM(float(row.time_to_tca) * DAY, rho, w, Ct + Cc, Ct, Cc,
                               float(row.risk), float(row.max_risk_estimate)))
        events.append(ev)
    return events
