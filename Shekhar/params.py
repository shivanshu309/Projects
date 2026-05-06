"""
params.py
Parameter file for the reduced SPMeT-style lithium-ion battery model.
"""

from dataclasses import dataclass


@dataclass
class BatteryParams:
    # Constants
    F: float = 96485.33289          # Faraday constant [C/mol]
    R: float = 8.314462618          # Gas constant [J/mol-K]

    # Geometry
    A_cell: float = 0.1027          # Electrode area [m^2]
    L_n: float = 85.2e-6            # Negative electrode thickness [m]
    L_s: float = 12.0e-6            # Separator thickness [m]
    L_p: float = 75.6e-6            # Positive electrode thickness [m]

    # Volume fractions
    eps_s_n: float = 0.75           # Negative electrode solid volume fraction [-]
    eps_e_n: float = 0.25           # Negative electrode electrolyte volume fraction [-]
    eps_e_s: float = 0.47           # Separator electrolyte volume fraction [-]
    eps_s_p: float = 0.665          # Positive electrode solid volume fraction [-]
    eps_e_p: float = 0.335          # Positive electrode electrolyte volume fraction [-]

    # Particle radii
    R_s_n: float = 5.86e-6          # Negative particle radius [m]
    R_s_p: float = 5.22e-6          # Positive particle radius [m]

    # Solid diffusion coefficients
    D_s_n: float = 3.9e-14          # Negative solid diffusivity [m^2/s]
    D_s_p: float = 1.0e-13          # Positive solid diffusivity [m^2/s]

    # Electrolyte transport
    D_e: float = 2.5e-10            # Electrolyte diffusivity [m^2/s]
    t_plus: float = 0.38            # Transference number [-]
    brugg: float = 1.5              # Bruggeman exponent [-]

    # Concentration limits
    c_e0: float = 1000.0            # Initial electrolyte concentration [mol/m^3]
    c_s_n_max: float = 31000.0      # Max negative solid concentration [mol/m^3]
    c_s_p_max: float = 51500.0      # Max positive solid concentration [mol/m^3]

    # Initial stoichiometries for charging case
    theta_n0: float = 0.50          # Initial negative stoichiometry [-]
    theta_p0: float = 0.55          # Initial positive stoichiometry [-]

    # Reaction parameters
    alpha_a: float = 0.5            # Anodic transfer coefficient [-]
    alpha_c: float = 0.5            # Cathodic transfer coefficient [-]
    k0_n: float = 2.0e-11           # Negative reaction rate constant [scaled]
    k0_p: float = 2.0e-11           # Positive reaction rate constant [scaled]

    # Electrical / thermal
    R_ohm: float = 0.015            # Lumped ohmic resistance [ohm]
    T_amb: float = 298.15           # Ambient temperature [K]
    T0: float = 298.15              # Initial temperature [K]
    m_cell: float = 0.045           # Cell mass [kg]
    Cp_cell: float = 1000.0         # Cell heat capacity [J/kg-K]
    h_conv: float = 10.0            # Convective coefficient [W/m^2-K]
    A_cooling: float = 0.010        # Cooling area [m^2]

    # Discretization
    N_r_n: int = 15                 # Negative particle radial nodes
    N_r_p: int = 15                 # Positive particle radial nodes
    N_x_n: int = 12                 # Electrolyte nodes in negative electrode
    N_x_s: int = 8                  # Electrolyte nodes in separator
    N_x_p: int = 12                 # Electrolyte nodes in positive electrode

    # Current input, positive = charging
    # Charge-discharge current profile
    I_chg: float = 3.0
    I_dis: float = -1.5

    t_charge_end: float = 1800.0
    t_rest1_end: float = 2100.0
    t_discharge_end: float = 3900.0
    t_rest2_end: float = 4200.0

    I_app: float = 1.5              # Applied current [A]
    t_final: float = 4200.0         # Simulation time [s]

    @property
    def a_s_n(self):
        return 3.0 * self.eps_s_n / self.R_s_n

    @property
    def a_s_p(self):
        return 3.0 * self.eps_s_p / self.R_s_p

    @property
    def L_total(self):
        return self.L_n + self.L_s + self.L_p

    @property
    def N_x_total(self):
        return self.N_x_n + self.N_x_s + self.N_x_p

    @property
    def capacity_Ah_est(self):
        # Approximate capacity from negative electrode inventory [Ah]
        return self.F * self.A_cell * self.L_n * self.eps_s_n * self.c_s_n_max / 3600.0