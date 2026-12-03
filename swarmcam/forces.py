"""High-fidelity force model for the truth simulation (all objects vectorised, SI units).

  * Earth gravity: point mass + zonals J2..J6 + sectoral C22/S22 (EGM96 values)
  * Atmospheric drag: NRLMSIS 2.1 total mass density (pymsis; Emmert et al. 2021) driven by
    the real F10.7 / Ap values recorded in the CDMs, co-rotating atmosphere, local scale height
  * Solar radiation pressure with cylindrical Earth shadow
  * Sun and Moon third-body gravity, low-precision analytic ephemerides
    (Montenbruck & Gill, "Satellite Orbits", Sec. 3.3.2)
The inertial frame is treated as true-of-date; Earth rotation enters through GMST.
"""
import numpy as np
from .constants import (MU, RE, OMEGA_E, JN, C22, S22, MU_SUN, MU_MOON, AU, P_SRP)

_EPS = np.radians(23.43929111)
_ROT_E = np.array([[1, 0, 0], [0, np.cos(_EPS), -np.sin(_EPS)], [0, np.sin(_EPS), np.cos(_EPS)]])
_ARCS = 3600.0 * 180.0 / np.pi


def _frac(x):
    return x - np.floor(x)


def sun_position(mjd):
    T = (mjd - 51544.5) / 36525.0
    M = 2 * np.pi * _frac(0.9931267 + 99.9973583 * T)
    L = 2 * np.pi * _frac(0.7859444 + M / (2 * np.pi) + (6892.0 * np.sin(M) + 72.0 * np.sin(2 * M)) / 1296.0e3)
    r = 149.619e9 - 2.499e9 * np.cos(M) - 0.021e9 * np.cos(2 * M)
    return _ROT_E @ np.array([r * np.cos(L), r * np.sin(L), 0.0])


def moon_position(mjd):
    T = (mjd - 51544.5) / 36525.0
    L0 = _frac(0.606433 + 1336.851344 * T)
    l = 2 * np.pi * _frac(0.374897 + 1325.552410 * T)
    lp = 2 * np.pi * _frac(0.993133 + 99.997361 * T)
    D = 2 * np.pi * _frac(0.827361 + 1236.853086 * T)
    F = 2 * np.pi * _frac(0.259086 + 1342.227825 * T)
    dL = (22640 * np.sin(l) - 4586 * np.sin(l - 2 * D) + 2370 * np.sin(2 * D) + 769 * np.sin(2 * l)
          - 668 * np.sin(lp) - 412 * np.sin(2 * F) - 212 * np.sin(2 * l - 2 * D)
          - 206 * np.sin(l + lp - 2 * D) + 192 * np.sin(l + 2 * D) - 165 * np.sin(lp - 2 * D)
          - 125 * np.sin(D) - 110 * np.sin(l + lp) + 148 * np.sin(l - lp) - 55 * np.sin(2 * F - 2 * D))
    L = 2 * np.pi * _frac(L0 + dL / 1296.0e3)
    S = F + (dL + 412 * np.sin(2 * F) + 541 * np.sin(lp)) / _ARCS
    h = F - 2 * D
    Nn = (-526 * np.sin(h) + 44 * np.sin(l + h) - 31 * np.sin(-l + h) - 23 * np.sin(lp + h)
          + 11 * np.sin(-lp + h) - 25 * np.sin(-2 * l + F) + 21 * np.sin(-l + F))
    B = (18520.0 * np.sin(S) + Nn) / _ARCS
    r = (385000e3 - 20905e3 * np.cos(l) - 3699e3 * np.cos(2 * D - l) - 2956e3 * np.cos(2 * D)
         - 570e3 * np.cos(2 * l) + 246e3 * np.cos(2 * l - 2 * D) - 205e3 * np.cos(lp - 2 * D)
         - 171e3 * np.cos(l + 2 * D) - 152e3 * np.cos(l + lp - 2 * D))
    return _ROT_E @ np.array([r * np.cos(L) * np.cos(B), r * np.sin(L) * np.cos(B), r * np.sin(B)])


def gmst(mjd):
    """Greenwich mean sidereal angle [rad] (IAU-82 linear term is ample here)."""
    d = mjd - 51544.5
    return np.radians((280.46061837 + 360.98564736629 * d) % 360.0)


class Environment:
    """Slowly varying quantities, refreshed once per control period."""

    def __init__(self, mjd0, f107, f107a, ap, use_msis=True):
        self.mjd0, self.f107, self.f107a, self.ap = mjd0, f107, f107a, ap
        self.use_msis = use_msis
        self.sun = sun_position(mjd0)
        self.moon = moon_position(mjd0)
        self.theta = gmst(mjd0)
        self.rho0, self.h0, self.H = 0.0, 500e3, 60e3
        self._msis = None

    def _density(self, mjd, r):
        """MSIS density at inertial position r (single point) and local scale height."""
        import pymsis
        th = gmst(mjd)
        rn = np.linalg.norm(r)
        lat = np.arcsin(r[2] / rn)
        lon = np.degrees(np.arctan2(r[1], r[0]) - th)
        lon = (lon + 180.0) % 360.0 - 180.0
        h = rn - RE * (1 - np.sin(lat) ** 2 / 298.257)          # geodetic altitude (1st order)
        date = np.datetime64('1858-11-17T00:00:00') + np.timedelta64(int(mjd * 86400e3), 'ms')
        aps = [[self.ap] * 7]
        out = pymsis.calculate([date, date], [lon, lon], [np.degrees(lat)] * 2,
                               [h / 1e3, h / 1e3 + 20.0], [self.f107] * 2, [self.f107a] * 2,
                               aps * 2)
        rho_a, rho_b = float(out[0, 0]), float(out[1, 0])
        H = 20e3 / max(np.log(rho_a / rho_b), 1e-3)
        return rho_a, h, H

    def update(self, t, r_ref, cached=None):
        mjd = self.mjd0 + t / 86400.0
        self.sun, self.moon, self.theta = sun_position(mjd), moon_position(mjd), gmst(mjd)
        if cached is not None:
            self.rho0, self.h0, self.H = cached
        elif self.use_msis:
            self.rho0, self.h0, self.H = self._density(mjd, r_ref)
        return self.rho0, self.h0, self.H


def accel(r, v, env, bc_drag, bc_srp, drag=True, srp=True, third=True, tess=True, jmax=6):
    """Total perturbed acceleration.  r, v: (M,3); bc_*: (M,) = C*A/m [m^2/kg]."""
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    rhat = r / rn[:, None]
    s = z / rn
    # --- zonal harmonics via Legendre recursion
    Pm2, Pm1 = np.ones_like(s), s
    dPm2, dPm1 = np.zeros_like(s), np.ones_like(s)
    dUdr = -MU / r2
    dUds = np.zeros_like(s)
    q1 = RE / rn
    q = q1.copy()
    for n in range(2, jmax + 1):
        q = q * q1
        Pn = ((2 * n - 1) * s * Pm1 - (n - 1) * Pm2) / n
        dPn = dPm2 + (2 * n - 1) * Pm1
        J = JN[n]
        dUdr = dUdr + MU / r2 * J * (n + 1) * q * Pn
        dUds = dUds - MU / rn * J * q * dPn
        Pm2, Pm1, dPm2, dPm1 = Pm1, Pn, dPm1, dPn
    a = dUdr[:, None] * rhat
    a = a - (dUds * s / rn)[:, None] * rhat
    a[:, 2] += dUds / rn
    # --- sectoral C22/S22 (Earth-fixed)
    if tess:
        c, sn = np.cos(env.theta), np.sin(env.theta)
        xe, ye = c * x + sn * y, -sn * x + c * y
        f = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
        k = 3.0 * MU * RE * RE
        r5, r7 = r2 * r2 * rn, r2 * r2 * r2 * rn
        gxe = k * ((2 * C22 * xe + 2 * S22 * ye) / r5 - 5 * f * xe / r7)
        gye = k * ((-2 * C22 * ye + 2 * S22 * xe) / r5 - 5 * f * ye / r7)
        gz = k * (-5 * f * z / r7)
        a[:, 0] += c * gxe - sn * gye
        a[:, 1] += sn * gxe + c * gye
        a[:, 2] += gz
    # --- third bodies
    if third:
        for mu3, s3 in ((MU_SUN, env.sun), (MU_MOON, env.moon)):
            d = s3[None, :] - r
            dn = np.linalg.norm(d, axis=1)
            a += mu3 * (d / dn[:, None] ** 3 - s3[None, :] / np.linalg.norm(s3) ** 3)
    # --- drag (co-rotating atmosphere, exponential variation about the reference altitude)
    if drag and env.rho0 > 0:
        lat_s2 = s * s
        h = rn - RE * (1 - lat_s2 / 298.257)
        rho = env.rho0 * np.exp(-(h - env.h0) / env.H)
        vrel = v.copy()
        vrel[:, 0] += OMEGA_E * y
        vrel[:, 1] -= OMEGA_E * x
        vn = np.linalg.norm(vrel, axis=1)
        a -= (0.5 * rho * bc_drag * vn)[:, None] * vrel
    # --- solar radiation pressure, cylindrical shadow
    if srp:
        shat = env.sun / np.linalg.norm(env.sun)
        along = r @ shat
        perp = np.linalg.norm(r - along[:, None] * shat[None, :], axis=1)
        lit = ~((along < 0) & (perp < RE))
        d = r - env.sun[None, :]
        dn = np.linalg.norm(d, axis=1)
        a += (lit * P_SRP * bc_srp * (AU / dn) ** 2 / dn)[:, None] * d
    return a
