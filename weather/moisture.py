"""Reduced column lifting and latent-heat-aware saturation adjustment.

No vertical grid or prognostic cloud water: condensate falls out immediately.
"""

import numpy as np

LATENT_K = 1200.0  # effective K per kg/kg; shared by evaporation/condensation
LAPSE_K_PER_M = 0.006


def saturation(temperature):
    """Simplified temperature-only saturation specific humidity (kg/kg)."""
    return 0.0076 * np.exp(0.06 * np.clip(temperature, -80, 65))


def moist_adjustment(
    temperature, humidity, vertical_motion, evaporation_factor, dt, active
):
    t = np.asarray(temperature, dtype=float).copy()
    q = np.asarray(humidity, dtype=float).copy()
    t -= LAPSE_K_PER_M * np.asarray(vertical_motion) * dt * active
    # Evaporation cools the same column that condensation heats. Solve its
    # saturation limit including this cooling, then apply a finite source rate.
    lo, hi = np.zeros_like(q), np.maximum(saturation(t) - q, 0.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        feasible = q + mid < saturation(t - LATENT_K * mid)
        lo, hi = np.where(feasible, mid, lo), np.where(feasible, hi, mid)
    evaporated = (
        0.5
        * (lo + hi)
        * (-np.expm1(-0.065 * np.asarray(evaporation_factor) * dt))
        * active
    )
    q += evaporated
    t -= LATENT_K * evaporated
    # Solve q-c = qsat(T+L*c); using the pre-heating saturation value alone
    # over-condenses and produces excessive first-hour rain and warming.
    lo, hi = np.zeros_like(q), np.maximum(q - saturation(t), 0.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        supersaturated = q - mid > saturation(t + LATENT_K * mid)
        lo, hi = np.where(supersaturated, mid, lo), np.where(supersaturated, hi, mid)
    condensed = 0.5 * (lo + hi) * (-np.expm1(-dt / 0.75)) * active
    return t + LATENT_K * condensed, q - condensed, condensed
