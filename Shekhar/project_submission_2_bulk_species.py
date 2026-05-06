import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os


# 1. Parameters


F = 96485.33289          # Faraday constant [C/mol]
R = 8.314472             # Gas constant [J/mol-K]
T = 293.15               # Temperature [K]

Area = 0.1027            # Electrode area [m^2]
L_n = 85.2e-6            # Negative electrode thickness [m]

epsilon_s_n = 0.75       # Solid volume fraction in negative electrode
epsilon_e_n = 0.25       # Electrolyte volume fraction in negative electrode
R_s_n = 5.86e-6          # Negative particle radius [m]

a_s_n = 3.0 * epsilon_s_n / R_s_n     # Specific surface area [m^2/m^3]

c_e0 = 1000.0            # Initial electrolyte Li+ concentration [mol/m^3]
c_e_min = 1.0            # Minimum allowed concentration [mol/m^3]

alpha_a = 0.5            # Anodic transfer coefficient
alpha_c = 0.5            # Cathodic transfer coefficient

i0_ref = 3.0e-3          # Reference exchange current density [A/m^2 active area]

Cdl = 50.0             # Double-layer capacitance [F/m^2 active area]

U_eq = 0.10              # Equilibrium potential [V]

I_app = 0.05             # Applied cell current [A]

# Convert applied cell current to interfacial current density.
# I = i_app_int * a_s * Area * L_n
i_app_int = I_app / (a_s_n * Area * L_n)   # [A/m^2 active area]


# 2. Butler-Volmer charge-transfer equation


def butler_volmer_current(c_e, delta_phi_dl):
    """
    Calculates Faradaic current density using Butler-Volmer kinetics.

    State dependence:
        i0 depends on electrolyte concentration.
        As c_e decreases, i0 decreases.

    Inputs:
        c_e          : electrolyte Li+ concentration [mol/m^3]
        delta_phi_dl : double-layer potential difference [V]

    Outputs:
        i_far : Faradaic current density [A/m^2 active area]
        eta   : charge-transfer overpotential [V]
        i0_eff: effective exchange current density [A/m^2 active area]
    """

    eta = delta_phi_dl - U_eq

    # Prevent nonphysical concentration in kinetic expression
    c_e_safe = max(c_e, c_e_min)

    # Simple concentration-dependent exchange current density
    i0_eff = i0_ref * np.sqrt(c_e_safe / c_e0)

    arg_a = alpha_a * F * eta / (R * T)
    arg_c = -alpha_c * F * eta / (R * T)

    # Avoid overflow in exponential terms
    arg_a = np.clip(arg_a, -100.0, 100.0)
    arg_c = np.clip(arg_c, -100.0, 100.0)

    i_far = i0_eff * (np.exp(arg_a) - np.exp(arg_c))

    return i_far, eta, i0_eff



# 3. ODE model

def bulk_species_model(t, y):
    """
    State vector:
        y[0] = c_e
        y[1] = delta_phi_dl

    Governing equations:

        Cdl d(delta_phi_dl)/dt = i_app - i_far

        epsilon_e dc_e/dt = -a_s i_far / F

    No electrolyte transport is included in this phase.
    """

    c_e = y[0]
    delta_phi_dl = y[1]

    i_far, eta, i0_eff = butler_volmer_current(c_e, delta_phi_dl)

    d_delta_phi_dt = (i_app_int - i_far) / Cdl

    dce_dt = -(a_s_n * i_far) / (epsilon_e_n * F)

    return [dce_dt, d_delta_phi_dt]


# 4. Event function to stop before nonphysical concentration

def ce_depletion_event(t, y):
    """
    Stops simulation when electrolyte concentration reaches c_e_min.
    """

    return y[0] - c_e_min


ce_depletion_event.terminal = True
ce_depletion_event.direction = -1


# 5. Simulation setup


t_start = 0.0
t_end = 1000.0
t_eval = np.linspace(t_start, t_end, 1000)

# Initial condition:
# c_e starts at 1000 mol/m^3.
# delta_phi_dl starts at U_eq, so eta = 0 initially.
y0 = [c_e0, U_eq]

solution = solve_ivp(
    bulk_species_model,
    [t_start, t_end],
    y0,
    method="BDF",
    t_eval=t_eval,
    events=ce_depletion_event,
    rtol=1e-8,
    atol=1e-10
)

t = solution.t
c_e = solution.y[0]
delta_phi_dl = solution.y[1]



# 6. Calculate output variables

i_far_array = np.zeros_like(t)
eta_array = np.zeros_like(t)
i0_eff_array = np.zeros_like(t)

for k in range(len(t)):
    i_far_array[k], eta_array[k], i0_eff_array[k] = butler_volmer_current(
        c_e[k],
        delta_phi_dl[k]
    )

i_app_array = i_app_int * np.ones_like(t)


# 7. Print key results

print("Project Submission 2: Bulk Species Balance")
print("--------------------------------------------------")
print(f"Applied cell current: {I_app:.6f} A")
print(f"Applied interfacial current density: {i_app_int:.6e} A/m^2")
print(f"Initial electrolyte concentration: {c_e[0]:.3f} mol/m^3")
print(f"Final electrolyte concentration: {c_e[-1]:.3f} mol/m^3")
print(f"Change in electrolyte concentration: {c_e[-1] - c_e[0]:.3f} mol/m^3")
print(f"Final double-layer potential: {delta_phi_dl[-1]:.6f} V")
print(f"Final overpotential: {eta_array[-1]:.6f} V")
print(f"Final Faradaic current density: {i_far_array[-1]:.6e} A/m^2")
print(f"Final exchange current density: {i0_eff_array[-1]:.6e} A/m^2")

if solution.t_events[0].size > 0:
    print(f"Simulation stopped because c_e reached {c_e_min} mol/m^3.")
    print(f"Stop time: {solution.t_events[0][0]:.3f} s")
else:
    print("Simulation completed full time window without electrolyte depletion.")



# 8. Plots and save figures
save_folder = "figures_submission_2"
os.makedirs(save_folder, exist_ok=True)
# Figure 1: Bulk electrolyte concentration
plt.figure(figsize=(8, 5))
plt.plot(t, c_e, linewidth=2)
plt.grid(True)
plt.xlabel("Time [s]")
plt.ylabel("Electrolyte concentration, $c_e$ [mol/m$^3$]")
plt.title("Bulk Electrolyte Li$^+$ Concentration Without Transport")
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "bulk_electrolyte_concentration.png"), dpi=300)


# Figure 2: Double-layer potential
plt.figure(figsize=(8, 5))
plt.plot(t, delta_phi_dl, linewidth=2)
plt.grid(True)
plt.xlabel("Time [s]")
plt.ylabel("Double-layer potential, $\\Delta \\phi_{dl}$ [V]")
plt.title("Double-Layer Potential Response")
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "double_layer_potential.png"), dpi=300)


# Figure 3: Overpotential
plt.figure(figsize=(8, 5))
plt.plot(t, eta_array, linewidth=2)
plt.grid(True)
plt.xlabel("Time [s]")
plt.ylabel("Overpotential, $\\eta$ [V]")
plt.title("Charge-Transfer Overpotential")
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "overpotential.png"), dpi=300)


# Figure 4: Applied current vs Faradaic current
plt.figure(figsize=(8, 5))
plt.plot(t, i_app_array, "--", linewidth=2, label="Applied current density")
plt.plot(t, i_far_array, linewidth=2, label="Faradaic current density")
plt.grid(True)
plt.xlabel("Time [s]")
plt.ylabel("Current density [A/m$^2$ active area]")
plt.title("Applied Current vs Faradaic Current")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "applied_vs_faradaic_current.png"), dpi=300)


# Figure 5: Exchange current density
plt.figure(figsize=(8, 5))
plt.plot(t, i0_eff_array, linewidth=2)
plt.grid(True)
plt.xlabel("Time [s]")
plt.ylabel("Exchange current density, $i_0$ [A/m$^2$]")
plt.title("Concentration-Dependent Exchange Current Density")
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "exchange_current_density.png"), dpi=300)

plt.show()
print(f"All figures saved in folder: {save_folder}")