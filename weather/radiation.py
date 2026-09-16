"""Diagnostic clouds and bounded radiative feedback for the reduced atmosphere.

Cloud cover is a humidity proxy, not a prognostic cloud-water field. Coefficients
are campaign tuning parameters, not measured optical or infrared properties.
"""

import numpy as np


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def cloud_fraction(relative_humidity):
    """Clear at <=65% RH, overcast at >=95% RH, smooth transition between."""
    return smoothstep((np.asarray(relative_humidity) - 0.65) / 0.30)


def darkness_weight(clear_light):
    """Full insulation in local darkness, fading out by 10% clear-sky light."""
    return 1 - smoothstep(np.asarray(clear_light) / 0.1)


def radiative_terms(
    config, light, dark, cloud, annual_light, strength, tau, baseline, temperature
):
    """Return implicit relaxation rate, explicit anomaly, and transmitted light.

    T_dark = baseline - tau * strength * annual_light.
    dT/dt = strength * transmitted_light + rate * (T_dark - T).
    Clouds only suppress cooling toward T_dark, never warming from below it.
    The sign is frozen per substep; the nonnegative rate is solved implicitly.
    """
    transmitted = light * (1 - config.cloud_shading * cloud)
    cooling = temperature > baseline - tau * strength * annual_light
    factor = 1 - config.cloud_night_insulation * cloud * dark * cooling
    return factor / tau, strength * (transmitted - factor * annual_light), transmitted
