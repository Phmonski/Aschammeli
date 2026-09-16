# Aschammeli — Open Alpha

**Version 0.1.0a1.** A desktop weather simulator for a Dungeon Master's adventures in Midgard. Choose the party's region, season, D20 roll and duration; then click the map and scrub through hourly weather, or export an animation.

Aschammeli combines three nested FiPy grids, geographic seasonal climates, a tilted fantasy sun, cloud shading, rainfall and estimates of storms, thunder, snow, blizzards and hail. The original map spans 9,900 km at 110 km per model unit. Every saved step represents one hour.

## Linux setup

Use Python 3.12 or newer. The current alpha was tested on Python 3.14. Install Python's Tk bindings and Cairo from your distribution. On Debian/Ubuntu:

```sh
sudo apt install python3 python3-venv python3-tk libcairo2 ffmpeg
```

Download and extract this repository, or clone it, then open a terminal in its directory:

```sh
bash scripts/setup-linux.sh
bash launch.sh
```

Setup creates a local `.venv` and installs Python dependencies. Launch does not install anything. FFmpeg is optional for MP4; GIF export works without it. The supplied runtime geography is ready to use

## First forecast

1. Choose a region and season, set a D20 roll, and start with **24 hours at resolution 4** for a quick preview.
2. Generate the forecast. Full resolution provides more terrain detail and takes longer.
3. Select **precipitation**, **precipitation_type**, **temperature**, **wind_speed**, or another layer. Click a point and move the hourly slider to read its weather.
4. Save an animation as GIF or MP4, or reopen the forecast directory later. Saved runs live in `runs/` and are not added to Git.

Low rolls favor harsh weather; high rolls favor fair weather. They also apply a small ongoing bias: at the default influence of 0.05, evaporation ranges from +5% on a 1 to −5% on a 20, and pressure acceleration from +2.5% to −2.5%. **Weather settings → D20 weather bias = 0** restores initial-condition-only behavior. The future weather seed is separate. A fair start can still become stormy, and more evaporation does not guarantee more rain at every location.

## Command line

```sh
.venv/bin/python aschammeli.py --version
.venv/bin/python aschammeli.py regions
.venv/bin/python aschammeli.py gui
.venv/bin/python aschammeli.py run --region alba_chryseia --season summer \
  --d20 20 --hours 24 --resolution 4 --output runs/first-forecast
.venv/bin/python aschammeli.py gui runs/first-forecast
.venv/bin/python aschammeli.py animate runs/first-forecast rain.gif \
  --field precipitation_type --stride 2
```

Run `aschammeli.py run --help` for tuning options, including `--d20-influence`, `--weather-seed`, `--synoptic-strength` and `--convection-strength`. The former `midgard_nested_coriolis.py` entry point remains compatible with existing commands.

## Open-alpha limitations

This is a fantasy weather generator, not a calibrated forecasting system. Thunder, hail and blizzard labels are diagnostic potentials. The model does not resolve a vertical atmosphere, individual storms, lightning, hailstones, snow depth or visibility. Northern winds and mountain rainfall can become excessive; broad pressure patterns can remain persistent. Preview and full resolutions can produce different forecasts.
