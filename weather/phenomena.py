"""Versioned weather indicators, not resolved convection or calibrated odds.

Thresholds are campaign defaults. Snow uses end-of-hour temperature to partition
the preceding hour's precipitation. Blizzard signals do not assert visibility
or a three-hour duration; hail/thunder use surface proxies, not CAPE/updrafts.
"""

import numpy as np

VERSION = 2
RISK_FIELDS = (
    "storm_risk",
    "thunderstorm_risk",
    "snow_intensity",
    "blizzard_risk",
    "hail_risk",
)
OUTPUT_FIELDS = RISK_FIELDS + (
    "weather_events",
    "snowfall_water_equivalent",
    "wind_convergence",
)
CATEGORICAL_FIELDS = RISK_FIELDS + ("weather_events",)
EVENT_NAMES = (
    "No signal",
    "Snow",
    "Strong wind",
    "Thunder potential",
    "Hail potential",
    "Blizzard-like",
)
EVENT_COLORS = ("#ebe9e2", "#74b9dc", "#dc9b36", "#b378cc", "#e26357", "#395a9d")
LEVEL_NAMES = {
    "storm_risk": ("No signal", "Strong winds", "Gale conditions", "Severe windstorm"),
    "thunderstorm_risk": (
        "No signal",
        "Thunderstorm potential: low",
        "Thunderstorm potential: moderate",
        "Thunderstorm potential: high",
    ),
    "snow_intensity": ("No signal", "Light snow", "Moderate snow", "Heavy snow"),
    "blizzard_risk": (
        "No signal",
        "Blowing-snow potential",
        "Blizzard-like conditions: moderate",
        "Blizzard-like conditions: high",
    ),
    "hail_risk": (
        "No signal",
        "Hail potential: low",
        "Hail potential: moderate",
        "Hail potential: high",
    ),
}

# Persist the actual rules with runs, so their meaning survives future tuning.
RULES = {
    "storm_wind_kmh": [50.0, 65.0, 90.0],
    "snow_water_equivalent_mm_h": [0.1, 1.0, 4.0],
    "snow_temperature_c": {"all_snow_at_or_below": 0.0, "no_snow_at_or_above": 2.0},
    "thunder_low": {
        "temperature_c": 8.0,
        "rh_percent": 75.0,
        "precipitation_mm_h": 0.5,
    },
    "thunder_moderate": {
        "precipitation_mm_h": 2.0,
        "convergence_per_hour": 0.02,
        "or_temperature_c": 18.0,
    },
    "thunder_high": {"precipitation_mm_h": 6.0, "convergence_per_hour": 0.05},
    "thunder_convective_precipitation_mm_h": 0.1,
    "hail_min_thunder_level": 2,
    "hail_precipitation_mm_h": [4.0, 8.0, 15.0],
    "hail_convergence_per_hour": [0.04, 0.08, 0.15],
    "blizzard_wind_kmh": [35.0, 56.0, 72.0],
    "blizzard_snow_water_equivalent_mm_h": [0.1, 0.5, 2.0],
}


def diagnose(
    temperature,
    relative_humidity,
    wind_speed,
    precipitation,
    convergence,
    valid=True,
    *,
    rules=None,
    convective_precipitation=None,
):
    """Vectorized signals with levels 0..3; levels are not probabilities."""
    rules = RULES if rules is None else rules
    temp, rh, wind, rain, lift, valid = np.broadcast_arrays(
        temperature, relative_humidity, wind_speed, precipitation, convergence, valid
    )
    rain = np.maximum(rain, 0)
    phase = rules["snow_temperature_c"]
    snow = rain * np.clip(
        (phase["no_snow_at_or_above"] - temp)
        / (phase["no_snow_at_or_above"] - phase["all_snow_at_or_below"]),
        0,
        1,
    )
    storm = sum(
        (wind >= threshold).astype(np.uint8) for threshold in rules["storm_wind_kmh"]
    )
    snow_level = sum(
        (snow >= threshold).astype(np.uint8)
        for threshold in rules["snow_water_equivalent_mm_h"]
    )
    low = rules["thunder_low"]
    thunder_gate = (
        (temp >= low["temperature_c"])
        & (rh >= low["rh_percent"])
        & (rain >= low["precipitation_mm_h"])
    )
    if (
        convective_precipitation is not None
        and "thunder_convective_precipitation_mm_h" in rules
    ):
        thunder_gate &= (
            np.asarray(convective_precipitation)
            >= rules["thunder_convective_precipitation_mm_h"]
        )
    moderate = rules["thunder_moderate"]
    high = rules["thunder_high"]
    thunder = thunder_gate.astype(np.uint8)
    thunder = np.where(
        thunder_gate
        & (rain >= moderate["precipitation_mm_h"])
        & (
            (lift >= moderate["convergence_per_hour"])
            | (temp >= moderate["or_temperature_c"])
        ),
        2,
        thunder,
    )
    thunder = np.where(
        thunder_gate
        & (rain >= high["precipitation_mm_h"])
        & (lift >= high["convergence_per_hour"]),
        3,
        thunder,
    )
    hail = np.zeros(temp.shape, dtype=np.uint8)
    for level, (amount, converge) in enumerate(
        zip(rules["hail_precipitation_mm_h"], rules["hail_convergence_per_hour"]), 1
    ):
        hail = np.where(
            (thunder >= rules["hail_min_thunder_level"])
            & (rain >= amount)
            & (lift >= converge),
            level,
            hail,
        )
    blizzard = np.zeros_like(hail)
    for level, (speed, amount) in enumerate(
        zip(rules["blizzard_wind_kmh"], rules["blizzard_snow_water_equivalent_mm_h"]), 1
    ):
        blizzard = np.where((wind >= speed) & (snow >= amount), level, blizzard)
    data = dict(
        storm_risk=storm,
        thunderstorm_risk=thunder,
        snow_intensity=snow_level,
        blizzard_risk=blizzard,
        hail_risk=hail,
    )
    data = {
        key: np.where(valid, value, 0).astype(np.uint8) for key, value in data.items()
    }
    # Strongest level wins. Ties prefer blizzard, hail, thunder, wind, then snow.
    event = np.zeros(temp.shape, dtype=np.uint8)
    strongest = np.zeros_like(event)
    for code, key in enumerate(
        (
            "snow_intensity",
            "storm_risk",
            "thunderstorm_risk",
            "hail_risk",
            "blizzard_risk",
        ),
        1,
    ):
        level = data[key]
        event = np.where((level > 0) & (level >= strongest), code, event)
        strongest = np.maximum(strongest, level)
    data["weather_events"] = event.astype(np.uint8)
    data["snowfall_water_equivalent"] = np.where(valid, snow, 0).astype(np.float32)
    data["wind_convergence"] = np.where(valid, np.maximum(lift, 0), 0).astype(
        np.float32
    )
    return data


def diagnose_grid(fields, dx, km_per_unit, valid):
    """Use km/h for wind and inverse hours for horizontal convergence.

    Only differences between valid cells contribute at a masked disk rim.
    One-sided differences are used where just one neighbor is available.
    """

    def derivative(values, axis):
        values = np.asarray(values)
        mask = np.broadcast_to(np.asarray(valid, dtype=bool), values.shape)
        forward = np.roll(mask, -1, axis=axis).copy()
        backward = np.roll(mask, 1, axis=axis).copy()
        end = [slice(None)] * values.ndim
        end[axis] = -1
        forward[tuple(end)] = False
        end[axis] = 0
        backward[tuple(end)] = False
        count = forward.astype(int) + backward.astype(int)
        delta = np.where(forward, np.roll(values, -1, axis=axis) - values, 0)
        delta += np.where(backward, values - np.roll(values, 1, axis=axis), 0)
        return delta / (dx * np.maximum(count, 1))

    convergence = np.maximum(
        -derivative(fields["u"], 1) - derivative(fields["v"], 0), 0
    )
    return diagnose(
        fields["temperature"],
        fields["relative_humidity"],
        np.hypot(fields["u"], fields["v"]) * km_per_unit,
        fields["precipitation"],
        convergence,
        valid,
        convective_precipitation=fields.get("convective_precipitation"),
    )


def indicators(values):
    """Structured, simultaneous signals for CLI/GUI point queries."""
    return [
        {
            "kind": key,
            "level": int(values[key]),
            "label": LEVEL_NAMES[key][int(values[key])],
        }
        for key in RISK_FIELDS
        if int(values.get(key, 0)) > 0
    ]


def indicator_summary(values):
    events = indicators(values)
    return (
        " · ".join(event["label"] for event in events)
        if events
        else "No extreme-weather signal"
    )
