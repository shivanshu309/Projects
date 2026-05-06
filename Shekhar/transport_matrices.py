"""
transport_matrices.py
Finite-difference helper functions for solid diffusion and electrolyte transport.
"""

import numpy as np


def solid_diffusion_rhs(c, D_s, R_s, j_mol):
    """
    Spherical particle diffusion using finite differences.

    Boundary condition at r = 0:
        dc/dr = 0

    Boundary condition at r = R:
        -D_s dc/dr = j_mol

    j_mol > 0 means lithium enters the particle.
    """

    c = np.asarray(c)
    N = len(c)
    dr = R_s / (N - 1)

    dc_dt = np.zeros_like(c)

    # Center node, symmetry
    dc_dt[0] = 6.0 * D_s * (c[1] - c[0]) / dr**2

    # Interior nodes
    for i in range(1, N - 1):
        r = i * dr

        d2 = (c[i + 1] - 2.0 * c[i] + c[i - 1]) / dr**2
        d1 = (c[i + 1] - c[i - 1]) / (2.0 * dr)

        dc_dt[i] = D_s * (d2 + 2.0 / r * d1)

    # Surface node using ghost node from flux boundary condition:
    # -D dc/dr = j_mol
    c_ghost = c[N - 2] + 2.0 * dr * j_mol / D_s

    r = R_s
    d2 = (c_ghost - 2.0 * c[N - 1] + c[N - 2]) / dr**2
    d1 = (c_ghost - c[N - 2]) / (2.0 * dr)

    dc_dt[N - 1] = D_s * (d2 + 2.0 / r * d1)

    return dc_dt


def electrolyte_grid(p):
    """
    Builds a uniform electrolyte grid over:
        negative electrode + separator + positive electrode
    """

    N = p.N_x_total
    x = np.linspace(0.0, p.L_total, N)
    dx = x[1] - x[0]

    eps = np.zeros(N)
    region = np.empty(N, dtype="U1")

    for k, xk in enumerate(x):
        if xk <= p.L_n:
            eps[k] = p.eps_e_n
            region[k] = "n"
        elif xk <= p.L_n + p.L_s:
            eps[k] = p.eps_e_s
            region[k] = "s"
        else:
            eps[k] = p.eps_e_p
            region[k] = "p"

    D_eff = p.D_e * eps**p.brugg

    return x, dx, eps, D_eff, region


def electrolyte_rhs(c_e, I, p):
    """
    Electrolyte concentration dynamics with diffusion and reaction source.

    Positive current means charging:
        Li+ is consumed in anode electrolyte.
        Li+ is produced in cathode electrolyte.
        Separator has no reaction source.

    The discrete reaction source is balanced so that total electrolyte
    species is conserved under zero-flux boundary conditions.
    """

    c_e = np.asarray(c_e)

    x, dx, eps, D_eff, region = electrolyte_grid(p)
    N = len(c_e)

    dc_dt = np.zeros_like(c_e)

    # Diffusion term with zero-flux boundaries
    for k in range(N):
        if k == 0:
            flux_left = 0.0
        else:
            D_face = 0.5 * (D_eff[k - 1] + D_eff[k])
            flux_left = -D_face * (c_e[k] - c_e[k - 1]) / dx

        if k == N - 1:
            flux_right = 0.0
        else:
            D_face = 0.5 * (D_eff[k] + D_eff[k + 1])
            flux_right = -D_face * (c_e[k + 1] - c_e[k]) / dx

        diffusion = -(flux_right - flux_left) / dx / eps[k]
        dc_dt[k] = diffusion

    # Reaction source terms
    neg_mask = region == "n"
    pos_mask = region == "p"

    i_n = I / (p.a_s_n * p.A_cell * p.L_n)

    # Anode electrolyte source during charging: Li+ consumption
    source_n = -(1.0 - p.t_plus) * p.a_s_n * i_n / (p.F * p.eps_e_n)

    reaction_source = np.zeros_like(c_e)
    reaction_source[neg_mask] = source_n

    # Choose cathode source so the discrete electrolyte species balance is conserved
    total_neg_source = np.sum(eps[neg_mask] * reaction_source[neg_mask])
    source_p = -total_neg_source / np.sum(eps[pos_mask])

    reaction_source[pos_mask] = source_p

    dc_dt += reaction_source

    return dc_dt