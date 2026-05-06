"""
plot_results.py
Plotting and figure saving functions for final reduced SPMeT model.
"""

import os
import matplotlib.pyplot as plt

from spmet_model import unpack_state


def save_all_plots(sol, outputs, p, folder="figures_final_spmet"):
    """
    Saves all final-project plots.
    """

    os.makedirs(folder, exist_ok=True)

    t = sol.t

    # Figure 1: Voltage
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["V"], linewidth=2)
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Cell voltage [V]")
    plt.title("Cell Voltage During Charging")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "cell_voltage.png"), dpi=300)

    # Figure 2: Temperature
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["T"], linewidth=2)
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Temperature [K]")
    plt.title("Lumped Cell Temperature")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "temperature.png"), dpi=300)

    # Figure 3: Electrolyte concentration average/min/max
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["ce_avg"], linewidth=2, label="Average")
    plt.plot(t, outputs["ce_min"], "--", linewidth=2, label="Minimum")
    plt.plot(t, outputs["ce_max"], ":", linewidth=2, label="Maximum")
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Electrolyte concentration [mol/m$^3$]")
    plt.title("Electrolyte Concentration Statistics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "electrolyte_concentration_stats.png"), dpi=300)

    # Figure 4: Electrolyte profiles at selected times
    x = outputs["x_electrolyte"] * 1e6

    plt.figure(figsize=(8, 5))

    #indices = [0, len(t) // 3, 2 * len(t) // 3, len(t) - 1]
    indices = [0, 5, 25, len(t) - 1]

    for idx in indices:
        _, _, c_e, _ = unpack_state(sol.y[:, idx], p)
        plt.plot(x, c_e, linewidth=2, label=f"t = {t[idx]:.0f} s")

    plt.grid(True)
    plt.xlabel("Cell thickness coordinate [µm]")
    plt.ylabel("Electrolyte concentration [mol/m$^3$]")
    plt.title("Electrolyte Concentration Profiles")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "electrolyte_profiles.png"), dpi=300)

    # Figure 5: Surface stoichiometry
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["theta_n"], linewidth=2, label="Negative electrode")
    plt.plot(t, outputs["theta_p"], linewidth=2, label="Positive electrode")
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Surface stoichiometry [-]")
    plt.title("Electrode Surface Stoichiometry")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "surface_stoichiometry.png"), dpi=300)

    # Figure 6: Overpotentials
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["eta_n"], linewidth=2, label="Negative electrode")
    plt.plot(t, outputs["eta_p"], linewidth=2, label="Positive electrode")
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Overpotential [V]")
    plt.title("Charge-Transfer Overpotentials")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "overpotentials.png"), dpi=300)

    # Figure 7: Anode potential / plating indicator
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["anode_potential"], linewidth=2)
    plt.axhline(0.0, linestyle="--", linewidth=2, label="Li plating threshold")
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Anode potential vs Li/Li$^+$ [V]")
    plt.title("Anode Potential and Plating Risk Indicator")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "anode_potential_plating_indicator.png"), dpi=300)

    # Figure 8: Current
    plt.figure(figsize=(8, 5))
    plt.plot(t, outputs["I"], linewidth=2)
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Applied current [A]")
    plt.title("Applied Current Profile")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "applied_current.png"), dpi=300)
    
    # Figure 9: Voltage and current together
    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(t, outputs["V"], linewidth=2, label="Voltage")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Cell voltage [V]")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(t, outputs["I"], "--", linewidth=2, label="Current")
    ax2.set_ylabel("Applied current [A]")

    plt.title("Voltage Response During One Charge-Discharge Cycle")
    fig.tight_layout()
    plt.savefig(os.path.join(folder, "voltage_current_cycle.png"), dpi=300)


    plt.show()

    print(f"All final SPMeT figures saved in: {folder}")