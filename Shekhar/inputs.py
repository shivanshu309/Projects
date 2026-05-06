"""
inputs.py
Input profiles for the reduced SPMeT model.

Sign convention:
    Positive current = charging
    Negative current = discharging
"""


def applied_current(t, p):
    """
    Charge-rest-discharge-rest current profile.

    The current values and switching times are read from the parameter object.
    This allows the same model to be used for baseline and parametric studies.
    """

    I_chg = getattr(p, "I_chg", 3.0)
    I_dis = getattr(p, "I_dis", -1.5)

    t_charge_end = getattr(p, "t_charge_end", 1800.0)
    t_rest1_end = getattr(p, "t_rest1_end", 2100.0)
    t_discharge_end = getattr(p, "t_discharge_end", 3900.0)
    t_rest2_end = getattr(p, "t_rest2_end", 4200.0)

    if 0.0 <= t < t_charge_end:
        return I_chg

    elif t_charge_end <= t < t_rest1_end:
        return 0.0

    elif t_rest1_end <= t < t_discharge_end:
        return I_dis

    elif t_discharge_end <= t <= t_rest2_end:
        return 0.0

    else:
        return 0.0