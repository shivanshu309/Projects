"""
electrochem_functions.py
Charge-transfer kinetics, exchange current density, and voltage calculation.
"""

import numpy as np
from ocv_functions import ocv_anode, ocv_cathode


def safe_concentration(c, cmax=None):
    if cmax is None:
        return max(float(c), 1e-9)
    return float(np.clip(c, 1e-9, 0.999999 * cmax))


def exchange_current_density(c_e, c_s_surf, c_s_max, k0, p):
    """
    Simplified exchange current density [A/m^2].

    i0 = F k0 sqrt(c_e c_s_surf (c_s_max - c_s_surf))
    """
    ce = safe_concentration(c_e)
    cs = safe_concentration(c_s_surf, c_s_max)
    return p.F * k0 * np.sqrt(ce * cs * (c_s_max - cs))


def inverse_butler_volmer(i_int, i0, T, p):
    """
    Symmetric inverse Butler-Volmer relation.

    i = 2 i0 sinh(F eta / (2RT))
    eta = (2RT/F) asinh(i / (2i0))
    """
    i0_safe = max(float(i0), 1e-12)
    return (2.0 * p.R * T / p.F) * np.arcsinh(i_int / (2.0 * i0_safe))


def reaction_currents_and_voltage(csn_surf, csp_surf, ce_n, ce_p, T, I, p):
    """
    Calculates reaction currents, overpotentials, OCVs, and terminal voltage.

    Positive I means charging.
    """
    theta_n = np.clip(csn_surf / p.c_s_n_max, 1e-4, 0.9999)
    theta_p = np.clip(csp_surf / p.c_s_p_max, 1e-4, 0.9999)

    U_n = ocv_anode(theta_n)
    U_p = ocv_cathode(theta_p)

    # Interfacial current densities [A/m^2 active area]
    i_n = I / (p.a_s_n * p.A_cell * p.L_n)
    i_p = I / (p.a_s_p * p.A_cell * p.L_p)

    i0_n = exchange_current_density(ce_n, csn_surf, p.c_s_n_max, p.k0_n, p)
    i0_p = exchange_current_density(ce_p, csp_surf, p.c_s_p_max, p.k0_p, p)

    # Charging convention:
    # Negative electrode undergoes reduction during charging.
    eta_n = -inverse_butler_volmer(i_n, i0_n, T, p)

    # Positive electrode undergoes oxidation during charging.
    eta_p = inverse_butler_volmer(i_p, i0_p, T, p)

    # Terminal voltage model
    V = U_p - U_n + eta_p - eta_n + I * p.R_ohm

    # Anode potential vs Li/Li+. Plating risk if this approaches/below 0 V.
    anode_potential = U_n + eta_n

    return {
        "theta_n": theta_n,
        "theta_p": theta_p,
        "U_n": U_n,
        "U_p": U_p,
        "i_n": i_n,
        "i_p": i_p,
        "i0_n": i0_n,
        "i0_p": i0_p,
        "eta_n": eta_n,
        "eta_p": eta_p,
        "V": V,
        "anode_potential": anode_potential,
    }


def heat_generation(I, eta_n, eta_p, T, p):
    """
    Lumped heat generation [W].
    Includes irreversible reaction heat and ohmic heat.
    """

    q_rxn = abs(I) * (abs(eta_n) + abs(eta_p))
    q_ohm = I**2 * p.R_ohm

    return q_rxn + q_ohm, q_rxn, q_ohm