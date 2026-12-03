"""Synthetic spacecraft bus, propulsion and navigation models.

The bus is a generic ~150 kg formation-flying smallsat with a nadir-pointing payload and six
body-fixed 1 N monopropellant thrusters (one per +/- body axis, lines of action through the
centre of mass), i.e. full 3-axis translational authority without slewing -- the configuration
flown on PRISMA/Mango.  Numbers are representative, not those of any specific vehicle.
"""
from dataclasses import dataclass
import numpy as np
from .constants import G0


@dataclass
class Bus:
    mass: float = 150.0          # kg (wet)
    span: float = 2.6            # m, maximum dimension (for the hard-body radius)
    cd: float = 2.2
    area_drag: float = 1.3       # m^2
    cr: float = 1.3
    area_srp: float = 2.2        # m^2
    thrust: float = 1.0          # N per thruster
    isp: float = 220.0           # s
    t_on_min: float = 0.07       # s  -> minimum impulse bit 0.07 N s (0.47 mm/s), cf. ECAPS 1 N HPGP
    duty_max: float = 0.30       # thermal duty-cycle limit per control period
    # execution errors (1-sigma)
    thrust_bias: float = 0.02    # per-thruster scale-factor bias, fixed over a run
    thrust_noise: float = 0.03   # pulse-to-pulse scale-factor noise
    point_bias: float = np.radians(0.3)    # attitude bias per axis
    point_noise: float = np.radians(0.2)   # attitude jitter per axis, per pulse
    # navigation: GNSS position fixes processed by an onboard Kalman filter
    nav_pos: float = 0.5         # m, 1-sigma white noise per axis per fix
    nav_qacc: float = 2.0e-8     # m/s^2, process-noise acceleration (unmodelled dynamics)
    nav_exec: float = 0.05       # assumed fractional burn-execution error (covariance inflation)

    @property
    def a_max(self):
        return self.thrust / self.mass * self.duty_max

    @property
    def mib_dv(self):
        return self.thrust * self.t_on_min / self.mass


class ThrusterModulator:
    """Pulse-width / pulse-frequency modulation of the commanded acceleration.

    Each control period the commanded impulse per axis is added to an accumulator; a thruster
    fires only if the accumulated request exceeds the minimum impulse bit, and on-time is
    capped by the duty-cycle limit.  Realised thrust includes scale-factor and pointing errors.
    """

    def __init__(self, bus, N, Ts, rng, ideal=False):
        self.bus, self.N, self.Ts, self.rng, self.ideal = bus, N, Ts, rng, ideal
        self.carry = np.zeros((N, 3))                       # N s
        self.mass = np.full(N, bus.mass)
        self.bias = np.zeros((N, 3, 2)) if ideal else rng.normal(0, bus.thrust_bias, (N, 3, 2))
        self.att_bias = np.zeros((N, 3)) if ideal else rng.normal(0, bus.point_bias, (N, 3))
        self.pulses = np.zeros(N, int)

    def command(self, u_cmd):
        """u_cmd (N,3) [m/s^2] -> (t_on (N,3) [s], F_vec (N,3,3) realised force of each axis
        thruster in the body/RTN frame [N], dv_ideal (N,3) commanded-and-accepted dv)."""
        b = self.bus
        if self.ideal:
            t_on = np.full((self.N, 3), self.Ts)
            F = np.einsum('ni,ij->nij', u_cmd * self.mass[:, None], np.eye(3))
            return t_on, F, u_cmd * self.Ts
        req = self.mass[:, None] * u_cmd * self.Ts + self.carry         # N s
        t_req = np.abs(req) / b.thrust
        fire = t_req >= b.t_on_min
        t_on = np.where(fire, np.minimum(t_req, b.duty_max * self.Ts), 0.0)
        sgn = np.sign(req)
        self.carry = np.where(fire, 0.0, req)
        scale = 1.0 + np.where(sgn > 0, self.bias[:, :, 0], self.bias[:, :, 1]) \
            + self.rng.normal(0, b.thrust_noise, (self.N, 3))
        # small-angle misalignment of the body frame w.r.t. RTN
        ang = self.att_bias + self.rng.normal(0, b.point_noise, (self.N, 3))
        F = np.zeros((self.N, 3, 3))
        for k in range(3):
            ek = np.zeros(3)
            ek[k] = 1.0
            d = ek[None, :] + np.cross(ang, ek[None, :])
            F[:, k, :] = (sgn[:, k] * b.thrust * scale[:, k] * fire[:, k])[:, None] * d
        self.pulses += fire.sum(axis=1)
        return t_on, F, sgn * b.thrust * t_on / self.mass[:, None]

    def burn_mass(self, impulse_abs):
        self.mass -= impulse_abs / (G0 * self.bus.isp)


class NavFilter:
    """Onboard relative navigation: a Kalman filter on the HCW deviation dynamics.

    Measurement: GNSS position of the satellite relative to its goal slot (white noise, nav_pos).
    Prediction: HCW model driven by the commanded pulses; process noise accounts for unmodelled
    accelerations and, after each burn, for thrust-execution error (covariance inflation).
    """

    def __init__(self, bus, N, Ts, n, rng, ideal=False):
        from .relmotion import hcw_discrete
        self.ideal, self.N, self.rng, self.bus, self.Ts = ideal, N, rng, bus, Ts
        self.Ad, self.Bd = hcw_discrete(n, Ts)
        self.Qn = self.Bd @ self.Bd.T * bus.nav_qacc ** 2 + np.diag([1e-8] * 3 + [1e-16] * 3)
        self.Rn = np.eye(3) * bus.nav_pos ** 2
        self.xh = None
        self.P = np.tile(np.diag([10.0 ** 2] * 3 + [0.01 ** 2] * 3), (N, 1, 1))

    def update(self, e_true, dv_cmd):
        """e_true (N,6): true deviation from the slot; dv_cmd (N,3): pulses commanded last period.
        Returns the estimate of the deviation."""
        if self.ideal:
            return e_true
        y = e_true[:, :3] + self.rng.normal(0, self.bus.nav_pos, (self.N, 3))
        if self.xh is None:                       # initialise from the first fix
            self.xh = np.hstack([y, np.zeros((self.N, 3))])
            return self.xh
        Ad, Bd = self.Ad, self.Bd
        self.xh = self.xh @ Ad.T + (dv_cmd / self.Ts) @ Bd.T
        ex = (self.bus.nav_exec * np.abs(dv_cmd)) ** 2                    # (N,3) execution variance
        self.P = Ad @ self.P @ Ad.T + self.Qn
        self.P[:, [3, 4, 5], [3, 4, 5]] += ex
        S = self.P[:, :3, :3] + self.Rn
        Kk = self.P[:, :, :3] @ np.linalg.inv(S)                          # (N,6,3)
        innov = y - self.xh[:, :3]
        self.xh = self.xh + np.einsum('nij,nj->ni', Kk, innov)
        self.P = self.P - Kk @ self.P[:, :3, :]
        self.P = 0.5 * (self.P + np.transpose(self.P, (0, 2, 1)))
        return self.xh
