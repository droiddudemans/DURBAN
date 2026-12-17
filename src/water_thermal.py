#---------Imports------------#
import math
from scipy.optimize import brentq

#---------Constants----------#
R_GAS = 8.314462618              # J/(mol K), CODATA 2018
M_H2O = 18.015e-3                # kg/mol (same value as in channel_fv.D_h2o_co2)
M_CO2 = 44.0098e-3               # kg/mol (Span & Wagner 1996; consistent with R_CO2 in channel_T)

#---------Functions----------#
def p_ice(T):
    """Saturation vapour pressure over ice [Pa], Murphy & Koop (2005) QJRMS 131, 1539, Eq. (7)."""
    return math.exp(9.550426 - 5723.265 / T + 3.53068 * math.log(T) - 0.00728332 * T)


def L_sub_molar(T):
    """Molar sublimation enthalpy [J/mol] from Clausius-Clapeyron on the same fit: R T^2 dln p/dT
    (ideal vapour, negligible ice volume). ~51.0 kJ/mol at 200 K, consistent with your 51000."""
    return R_GAS * (5723.265 + 3.53068 * T - 0.00728332 * T * T)


def frost_point(p_h2o):
    """Temperature [K] at which p_ice = p_h2o (Pa)."""
    return brentq(lambda T: p_ice(T) - p_h2o, 100.0, 300.0)

def latent_upper_bound(s, vmr_ppmv, u_mean, H):
    """Largest conceivable latent power per face per unit width [W/m]: ALL water vapour entering the half-channel
    is deposited. mdot = rho * w_H2O * u * H/2, w = mass fraction = vmr * M_H2O / M_CO2, times Ls [J/kg]."""
    w = vmr_ppmv * 1e-6 * M_H2O / M_CO2
    return s["rho"] * w * u_mean * (H / 2) * L_sub_molar(s["T_ref"] if "T_ref" in s else 200.0) / M_H2O