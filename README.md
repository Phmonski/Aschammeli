# Aschammeli

Aschammeli simulates local weather on Midgard with the three-dimensional
[Energy Research and Forecasting model](https://github.com/erf-model/ERF).
It uses prepared Midgard geography, seasonal solar heating, and an initial
atmospheric sounding to calculate wind, temperature, clouds, and precipitation
through the atmospheric column.

## Run locally

Use Linux with Python 3.12 or newer and the [ERF build prerequisites](ATMOSPHERE_3D.md#build-and-run).
The desktop viewer also needs the Python Tk bindings.

```sh
bash scripts/setup-linux.sh
.venv/bin/python scripts/build_erf.py --jobs 2
bash launch.sh run-3d --centre-x 0 --centre-y 0 --sounding fair \
  --width-km 16 --spacing-km 2 --levels 16 --hours 0.16666666666666666 \
  --ranks 1 --surface-interval-s 60 --output runs/fair-smoke
bash launch.sh view-3d runs/fair-smoke
```

Open the desktop launcher with `bash launch.sh`. The forecast viewer has
interactive maps, vertical cross-sections, and a rotatable 3D cloud view.
Use `bash launch.sh regions`
to list predefined regions and `bash launch.sh run-3d --help` for forecast
settings. Completed forecasts can be queried by location, time, and altitude
with `query-3d`.

## Model and server

- [3D model guide](ATMOSPHERE_3D.md) covers settings, archive formats, checkpoint restart, and calibration commands.
- [3D validation](ATMOSPHERE_3D_VALIDATION.md) records the fair-weather and storm tests, boundary studies, predictability experiments, and Earth comparisons.
- [Server setup](SERVER_SETUP.md) covers Docker deployment and resource limits.

The standard forecast uses a local domain with prescribed lateral conditions.
The nested-domain experiments and Earth comparisons are available in
[`scripts/erf`](scripts/erf). Generated forecasts and local build files are stored
outside version control.
