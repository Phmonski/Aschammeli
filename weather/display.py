"""Viewer-only classifications; these never change saved weather or physics."""

import numpy as np
from .phenomena import RULES

PRECIPITATION_NAMES = (
    "Dry / below 0.01 mm/h",
    "Rain",
    "Rain / snow mix",
    "Snow",
    "Thunder potential",
    "Hail potential",
    "Blizzard-like",
)
PRECIPITATION_COLORS = (
    "#eeeae0",
    "#30964b",
    "#a06cb5",
    "#59b7e6",
    "#eeb536",
    "#db5365",
    "#345dba",
)


def precipitation_type(fields, rules=None):
    """Endpoint temperature partitions hourly precipitation; hazards are proxies.

    Priority is blizzard, hail, thunder, then ordinary phase. Dry windstorms
    never become a precipitation category. Intensity stays in the mm/h layer.
    """
    phase = (RULES if rules is None else rules)["snow_temperature_c"]
    temp = np.asarray(fields["temperature"])
    wet = np.asarray(fields["precipitation"]) >= 0.01
    kind = np.ones(temp.shape, dtype=np.uint8)
    kind = np.where(temp < phase["no_snow_at_or_above"], 2, kind)
    kind = np.where(temp <= phase["all_snow_at_or_below"], 3, kind)
    for code, key in ((4, "thunderstorm_risk"), (5, "hail_risk"), (6, "blizzard_risk")):
        kind = np.where(np.asarray(fields.get(key, 0)) > 0, code, kind)
    return np.where(wet, kind, 0).astype(np.uint8)
