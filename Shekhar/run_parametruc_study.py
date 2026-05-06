"""
run_parametric_study.py
This script runs:
    1. Charge-current sweep:
        I_chg = 1.5, 3.0, 4.0 A
        I_dis fixed at -1.5 A

    2. Discharge-current sweep:
        I_dis = -1.5, -3.0, -4.0 A
        I_chg fixed at +3.0 A
It generates comparison plots and a summary CSV file.
"""
import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from params import BatteryParams
from spmet_model import initial_state, rhs, calculate_outputs


def run_case(p, label):
    """
    Runs one SPMeT simulation case.
    """

    y0 = initial_state(p)

    t_eval = np.linspace(0.0, p.t_final, 800)

    print(f"\nRunning case: {label}")
    print(f"  I_chg = {p.I_chg:.2f} A")
    print(f"  I_dis = {p.I_dis:.2f} A")
    print(f"  t_final = {p.t_final:.1f} s")

    sol = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(0.0, p.t_final),
        y0=y0,
        method="BDF",
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-8,
    )

    if not sol.success:
        raise RuntimeError(f"Solver failed for {label}: {sol.message}")

    outputs = calculate_outputs(sol.t, sol.y, p)

    return sol, outputs


def get_summary_metrics(label, p, sol, outputs):
    """
    Extracts important scalar quantities for table/report.
    """

    ce_spread = outputs["ce_max"] - outputs["ce_min"]

    metrics = {
        "case": label,
        "I_chg_A": p.I_chg,
        "I_dis_A": p.I_dis,
        "peak_voltage_V": np.max(outputs["V"]),
        "min_voltage_V": np.min(outputs["V"]),
        "final_voltage_V": outputs["V"][-1],
        "peak_temperature_K": np.max(outputs["T"]),
        "final_temperature_K": outputs["T"][-1],
        "min_anode_potential_V": np.min(outputs["anode_potential"]),
        "max_anode_potential_V": np.max(outputs["anode_potential"]),
        "max_delta_ce_mol_m3": np.max(ce_spread),
        "final_theta_n": outputs["theta_n"][-1],
        "final_theta_p": outputs["theta_p"][-1],
    }

    return metrics


def plot_comparison(results, quantity, ylabel, title, filename, folder):
    """
    Generic comparison plot for one output quantity.
    """

    plt.figure(figsize=(8, 5))

    for label, data in results.items():
        sol = data["sol"]
        outputs = data["outputs"]
        plt.plot(sol.t, outputs[quantity], linewidth=2, label=label)

    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename), dpi=300)


def plot_current_comparison(results, title, filename, folder):
    """
    Plot applied current profiles for comparison.
    """

    plt.figure(figsize=(8, 5))

    for label, data in results.items():
        sol = data["sol"]
        outputs = data["outputs"]
        plt.plot(sol.t, outputs["I"], linewidth=2, label=label)

    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Applied current [A]")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename), dpi=300)


def plot_ce_spread_comparison(results, title, filename, folder):
    """
    Plot electrolyte concentration polarization:
        Delta c_e = c_e,max - c_e,min
    """

    plt.figure(figsize=(8, 5))

    for label, data in results.items():
        sol = data["sol"]
        outputs = data["outputs"]
        ce_spread = outputs["ce_max"] - outputs["ce_min"]
        plt.plot(sol.t, ce_spread, linewidth=2, label=label)

    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel(r"$\Delta c_e = c_{e,\max} - c_{e,\min}$ [mol/m$^3$]")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename), dpi=300)


def plot_voltage_current_for_case(label, data, folder):
    """
    Voltage and current on the same plot for one representative case.
    """

    sol = data["sol"]
    outputs = data["outputs"]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(sol.t, outputs["V"], linewidth=2, label="Voltage")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Cell voltage [V]")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(sol.t, outputs["I"], "--", linewidth=2, label="Current")
    ax2.set_ylabel("Applied current [A]")

    plt.title(f"Voltage-Current Response: {label}")
    fig.tight_layout()

    safe_label = label.replace(" ", "_").replace("=", "").replace(".", "p").replace("-", "m")
    plt.savefig(os.path.join(folder, f"voltage_current_{safe_label}.png"), dpi=300)


def run_charge_current_sweep(base_p, folder):
    """
    Sweep charging current while keeping discharge current fixed.
    """

    charge_currents = [1.5, 3.0, 4.0]
    fixed_discharge_current = -1.5

    results = {}
    summary_rows = []

    for I_chg in charge_currents:
        p = copy.deepcopy(base_p)
        p.I_chg = I_chg
        p.I_dis = fixed_discharge_current

        label = f"I_chg = {I_chg:.1f} A"

        sol, outputs = run_case(p, label)
        results[label] = {"p": p, "sol": sol, "outputs": outputs}

        summary_rows.append(get_summary_metrics(label, p, sol, outputs))

    # Comparison plots
    plot_comparison(
        results,
        quantity="V",
        ylabel="Cell voltage [V]",
        title="Effect of Charging Current on Cell Voltage",
        filename="charge_sweep_voltage.png",
        folder=folder,
    )

    plot_comparison(
        results,
        quantity="T",
        ylabel="Temperature [K]",
        title="Effect of Charging Current on Cell Temperature",
        filename="charge_sweep_temperature.png",
        folder=folder,
    )

    plot_comparison(
        results,
        quantity="anode_potential",
        ylabel="Anode potential vs Li/Li$^+$ [V]",
        title="Effect of Charging Current on Plating Risk",
        filename="charge_sweep_anode_potential.png",
        folder=folder,
    )

    plot_ce_spread_comparison(
        results,
        title="Effect of Charging Current on Electrolyte Concentration Polarization",
        filename="charge_sweep_delta_ce.png",
        folder=folder,
    )

    plot_comparison(
        results,
        quantity="theta_n",
        ylabel="Negative electrode surface stoichiometry [-]",
        title="Effect of Charging Current on Negative Electrode Stoichiometry",
        filename="charge_sweep_theta_n.png",
        folder=folder,
    )

    plot_current_comparison(
        results,
        title="Charge-Current Sweep Input Profiles",
        filename="charge_sweep_current_profiles.png",
        folder=folder,
    )

    return results, summary_rows


def run_discharge_current_sweep(base_p, folder):
    """
    Sweep discharge current while keeping charge current fixed.
    """

    fixed_charge_current = 3.0
    discharge_currents = [-1.5, -3.0, -4.0]

    results = {}
    summary_rows = []

    for I_dis in discharge_currents:
        p = copy.deepcopy(base_p)
        p.I_chg = fixed_charge_current
        p.I_dis = I_dis

        label = f"I_dis = {I_dis:.1f} A"

        sol, outputs = run_case(p, label)
        results[label] = {"p": p, "sol": sol, "outputs": outputs}

        summary_rows.append(get_summary_metrics(label, p, sol, outputs))

    # Comparison plots
    plot_comparison(
        results,
        quantity="V",
        ylabel="Cell voltage [V]",
        title="Effect of Discharge Current on Cell Voltage",
        filename="discharge_sweep_voltage.png",
        folder=folder,
    )

    plot_comparison(
        results,
        quantity="T",
        ylabel="Temperature [K]",
        title="Effect of Discharge Current on Cell Temperature",
        filename="discharge_sweep_temperature.png",
        folder=folder,
    )

    plot_comparison(
        results,
        quantity="anode_potential",
        ylabel="Anode potential vs Li/Li$^+$ [V]",
        title="Effect of Discharge Current on Anode Potential",
        filename="discharge_sweep_anode_potential.png",
        folder=folder,
    )

    plot_ce_spread_comparison(
        results,
        title="Effect of Discharge Current on Electrolyte Concentration Polarization",
        filename="discharge_sweep_delta_ce.png",
        folder=folder,
    )

    plot_comparison(
        results,
        quantity="theta_n",
        ylabel="Negative electrode surface stoichiometry [-]",
        title="Effect of Discharge Current on Negative Electrode Stoichiometry",
        filename="discharge_sweep_theta_n.png",
        folder=folder,
    )

    plot_current_comparison(
        results,
        title="Discharge-Current Sweep Input Profiles",
        filename="discharge_sweep_current_profiles.png",
        folder=folder,
    )

    return results, summary_rows


def main():
    folder = "figures_parametric_study"
    os.makedirs(folder, exist_ok=True)

    base_p = BatteryParams()

    # Use same timing for all cases.
    # This gives a clean comparison of current-magnitude effect.
    base_p.t_charge_end = 1800.0
    base_p.t_rest1_end = 2100.0
    base_p.t_discharge_end = 3900.0
    base_p.t_rest2_end = 4200.0
    base_p.t_final = 4200.0

    print("Starting parametric study...")

    charge_results, charge_summary = run_charge_current_sweep(base_p, folder)
    discharge_results, discharge_summary = run_discharge_current_sweep(base_p, folder)

    # Save one representative voltage-current plot
    if "I_chg = 3.0 A" in charge_results:
        plot_voltage_current_for_case(
            "I_chg = 3.0 A, I_dis = -1.5 A",
            charge_results["I_chg = 3.0 A"],
            folder,
        )

    # Create summary tables
    charge_df = pd.DataFrame(charge_summary)
    discharge_df = pd.DataFrame(discharge_summary)

    charge_csv = os.path.join(folder, "charge_current_sweep_summary.csv")
    discharge_csv = os.path.join(folder, "discharge_current_sweep_summary.csv")

    charge_df.to_csv(charge_csv, index=False)
    discharge_df.to_csv(discharge_csv, index=False)

    print("\nCharge-current sweep summary:")
    print(charge_df.to_string(index=False))

    print("\nDischarge-current sweep summary:")
    print(discharge_df.to_string(index=False))

    print(f"\nAll figures saved in: {folder}")
    print(f"Charge summary saved to: {charge_csv}")
    print(f"Discharge summary saved to: {discharge_csv}")

    plt.show()


if __name__ == "__main__":
    main()