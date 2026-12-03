"""Physical constants (SI). Gravity field values: EGM96 (unnormalised)."""

MU = 3.986004418e14          # m^3/s^2
RE = 6378137.0               # m
OMEGA_E = 7.292115e-5        # rad/s
# zonal harmonics J2..J6 (EGM96, J_n = -C_n0 unnormalised)
JN = {2: 1.08262668355e-3, 3: -2.53265648533e-6, 4: -1.61962159137e-6,
      5: -2.27296082869e-7, 6: 5.40681239107e-7}
C22, S22 = 1.57446037456e-6, -9.03803806639e-7   # sectoral degree-2 terms
MU_SUN = 1.32712440018e20
MU_MOON = 4.9048695e12
AU = 1.495978707e11
P_SRP = 4.56e-6              # N/m^2 at 1 AU
G0 = 9.80665
DAY = 86400.0
