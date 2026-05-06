"""
run_simulation.py
"""

import numpy as np
from scipy.integrate import solve_ivp

from params import BatteryParams
from spmet_model import initial_state, rhs, calculate_outputs
from plot_results import save_all_plots


def main():
    p = BatteryParams()

    y0 = initial_state(p)

    t_eval = np.linspace(0.0, p.t_final, 600)

    print("Running final reduced SPMeT model...")
    print(f"Estimated capacity: {p.capacity_Ah_est:.3f} Ah")
    print(f"Applied current: {p.I_app:.3f} A")
    print(f"Approximate C-rate: {p.I_app / p.capacity_Ah_est:.3f} C")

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
        print("Solver failed:")
        print(sol.message)
        return

    outputs = calculate_outputs(sol.t, sol.y, p)

    print("Simulation complete.")
    print(f"Initial voltage: {outputs['V'][0]:.4f} V")
    print(f"Final voltage: {outputs['V'][-1]:.4f} V")
    print(f"Initial temperature: {outputs['T'][0]:.2f} K")
    print(f"Final temperature: {outputs['T'][-1]:.2f} K")
    print(f"Initial average electrolyte concentration: {outputs['ce_avg'][0]:.2f} mol/m^3")
    print(f"Final average electrolyte concentration: {outputs['ce_avg'][-1]:.2f} mol/m^3")
    print(f"Final negative surface stoichiometry: {outputs['theta_n'][-1]:.4f}")
    print(f"Final positive surface stoichiometry: {outputs['theta_p'][-1]:.4f}")
    print(f"Minimum anode potential: {outputs['anode_potential'].min():.4f} V vs Li/Li+")

    save_all_plots(sol, outputs, p)


if __name__ == "__main__":
    main()