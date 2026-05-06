"""
ocv_functions.py
Simplified thermodynamic open-circuit-potential functions.
"""

import numpy as np


def clamp_theta(theta):
    return np.clip(theta, 1e-4, 0.9999)


def ocv_anode(theta_n):
    """
    Graphite-like negative electrode OCP vs Li/Li+ [V].
    theta_n increases during charging.
    """
    th = clamp_theta(theta_n)
    U = 0.08 + 0.12 * np.exp(-8.0 * th) + 0.02 * np.tanh(20.0 * (0.15 - th))
    return float(U)


def ocv_cathode(theta_p):
    """
    NMC-like positive electrode OCP vs Li/Li+ [V].
    theta_p decreases during charging.
    """
    th = clamp_theta(theta_p)
    U = 4.25 - 0.45 * th + 0.05 * np.tanh(12.0 * (0.45 - th))
    return float(U)


def docv_anode_dtheta(theta_n):
    h = 1e-5
    return (ocv_anode(theta_n + h) - ocv_anode(theta_n - h)) / (2.0 * h)


def docv_cathode_dtheta(theta_p):
    h = 1e-5
    return (ocv_cathode(theta_p + h) - ocv_cathode(theta_p - h)) / (2.0 * h)