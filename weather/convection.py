"""Prognostic convective-energy proxy and a finite release closure.

Energy is J/kg in a reduced column, not CAPE integrated from a sounding. Heat
can recharge fair starts; moisture and lift gate release, which supplies an
area-averaged updraft. No thunder or rain event is inserted directly.
"""

import numpy as np
from .radiation import smoothstep


def convective_adjustment(
    energy, temperature, rh, heating, mechanical_lift, dt, strength
):
    warmth = smoothstep((np.asarray(temperature) - 2) / 20)
    charge = 90 * np.maximum(heating, 0) * warmth
    stored = (np.maximum(energy, 0) + dt * charge) / (1 + dt / 96.0)
    moisture = smoothstep((np.asarray(rh) - 0.60) / 0.25)
    available = smoothstep((stored - 350) / 650)
    trigger = np.maximum(
        smoothstep(np.maximum(mechanical_lift, 0) / 100),
        smoothstep((stored - 900) / 900),
    )
    activation = strength * moisture * available * trigger
    released = stored * (-np.expm1(-activation * dt / 2.0))
    return stored - released, 0.8 * released / dt, charge
