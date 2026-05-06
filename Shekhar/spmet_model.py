"""
spmet_model.py
Reduced SPMeT-style lithium-ion battery model.

States:
    c_s_n(r,t): negative particle concentration
    c_s_p(r,t): positive particle concentration
    c_e(x,t): electrolyte concentration
    T(t): lumped cell temperature
"""

import numpy as np

from inputs import applied_current
from transport_matrices import solid_diffusion_rhs, electrolyte_rhs, electrolyte_grid
from electrochem_functions import reaction_currents_and_voltage, heat_generation


def initial_state(p):
    """
    Builds the initial state vector.
    """

    c_s_n0 = p.theta_n0 * p.c_s_n_max * np.ones(p.N_r_n)
    c_s_p0 = p.theta_p0 * p.c_s_p_max * np.ones(p.N_r_p)
    c_e0 = p.c_e0 * np.ones(p.N_x_total)
    T0 = np.array([p.T0])

    return np.concatenate([c_s_n0, c_s_p0, c_e0, T0])


def unpack_state(y, p):
    """
    Splits the long state vector into physical states.
    """

    i1 = p.N_r_n
    i2 = i1 + p.N_r_p
    i3 = i2 + p.N_x_total

    c_s_n = y[:i1]
    c_s_p = y[i1:i2]
    c_e = y[i2:i3]
    T = y[i3]

    return c_s_n, c_s_p, c_e, T


def rhs(t, y, p):
    """
    Right-hand side of the reduced SPMeT ODE system.
    """

    c_s_n, c_s_p, c_e, T = unpack_state(y, p)

    I = applied_current(t, p)

    # Local electrolyte concentrations near the electrodes
    x, dx, eps, D_eff, region = electrolyte_grid(p)

    ce_n = float(np.mean(c_e[region == "n"]))
    ce_p = float(np.mean(c_e[region == "p"]))

    # Electrochemical outputs
    out = reaction_currents_and_voltage(
        csn_surf=c_s_n[-1],
        csp_surf=c_s_p[-1],
        ce_n=ce_n,
        ce_p=ce_p,
        T=T,
        I=I,
        p=p,
    )

    # Molar flux into solid particles [mol/m^2-s]
    # Positive I = charging:
    # lithium enters anode and leaves cathode.
    j_mol_n = I / (p.F * p.a_s_n * p.A_cell * p.L_n)
    j_mol_p = -I / (p.F * p.a_s_p * p.A_cell * p.L_p)

    dc_s_n_dt = solid_diffusion_rhs(c_s_n, p.D_s_n, p.R_s_n, j_mol_n)
    dc_s_p_dt = solid_diffusion_rhs(c_s_p, p.D_s_p, p.R_s_p, j_mol_p)

    dc_e_dt = electrolyte_rhs(c_e, I, p)

    q_total, q_rxn, q_ohm = heat_generation(I, out["eta_n"], out["eta_p"], T, p)

    q_cooling = p.h_conv * p.A_cooling * (T - p.T_amb)

    dT_dt = (q_total - q_cooling) / (p.m_cell * p.Cp_cell)

    return np.concatenate([dc_s_n_dt, dc_s_p_dt, dc_e_dt, [dT_dt]])


def calculate_outputs(t, y_matrix, p):
    """
    Calculates model outputs for plotting after solve_ivp.

    y_matrix shape:
        [n_states, n_times]
    """

    outputs = {
        "I": [],
        "V": [],
        "T": [],
        "theta_n": [],
        "theta_p": [],
        "U_n": [],
        "U_p": [],
        "eta_n": [],
        "eta_p": [],
        "anode_potential": [],
        "ce_avg": [],
        "ce_min": [],
        "ce_max": [],
        "i0_n": [],
        "i0_p": [],
    }

    x, dx, eps, D_eff, region = electrolyte_grid(p)

    for k, tk in enumerate(t):
        y = y_matrix[:, k]

        c_s_n, c_s_p, c_e, T = unpack_state(y, p)

        I = applied_current(tk, p)

        ce_n = float(np.mean(c_e[region == "n"]))
        ce_p = float(np.mean(c_e[region == "p"]))

        out = reaction_currents_and_voltage(
            c_s_n[-1],
            c_s_p[-1],
            ce_n,
            ce_p,
            T,
            I,
            p,
        )

        outputs["I"].append(I)
        outputs["V"].append(out["V"])
        outputs["T"].append(T)
        outputs["theta_n"].append(out["theta_n"])
        outputs["theta_p"].append(out["theta_p"])
        outputs["U_n"].append(out["U_n"])
        outputs["U_p"].append(out["U_p"])
        outputs["eta_n"].append(out["eta_n"])
        outputs["eta_p"].append(out["eta_p"])
        outputs["anode_potential"].append(out["anode_potential"])
        #outputs["ce_avg"].append(np.mean(c_e))
        ce_weighted_avg = np.sum(eps * c_e) / np.sum(eps)
        outputs["ce_avg"].append(ce_weighted_avg)
        outputs["ce_min"].append(np.min(c_e))
        outputs["ce_max"].append(np.max(c_e))
        outputs["i0_n"].append(out["i0_n"])
        outputs["i0_p"].append(out["i0_p"])

    for key in outputs:
        outputs[key] = np.asarray(outputs[key])

    outputs["x_electrolyte"] = x
    outputs["region"] = region

    return outputs