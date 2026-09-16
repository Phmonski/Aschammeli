# Validation

## Aschammeli 0.1.0a1 — Open Alpha

- **104 tests pass** with runtime warnings treated as errors after formatting the maintained Python code. Black checked AST equivalence for formatting changes. New tests verify D20 bounds, symmetry, monotonicity, disabling, old archive compatibility, actual evaporation response and the corresponding wave speed.
- The precipitation colorbar regression checks its bounding box through repeated redraws and layer changes. Before the fix, normalized height fell from 0.73333 to 0.60332 after five precipitation redraws. After the fix it remains 0.73333 through ten redraws; the single extension triangle accounts for the difference from the 0.77 map height. Measurements: [alpha-colorbar.json](docs/alpha-colorbar.json).
- `runs/aschammeli-alpha-fair` completed 24 hours at preview resolution with D20 20 and the new default influence 0.05. All fields are finite, moisture and convective energy are nonnegative, convective rain is bounded by total rain, and hourly precipitation agrees with accumulated increments. [Archive checks](docs/alpha-validation.json) record the measurements.
- New archives identify Aschammeli, version 0.1.0a1, and Open Alpha; dynamics version is 4. The fair-run effective evaporation and pressure-acceleration multipliers are 0.95 and 0.975. Legacy archives without an influence setting load with zero influence.
- The standalone 13.5 MiB sharing snapshot also passes all 104 tests from its own directory. ZIP integrity and all 104 file hashes were verified. Its runtime does not need the excluded SVG or detailed source maps. The new precipitation GIF contains nine frames.
- The Linux launcher and setup scripts pass shell syntax checks; the new CLI reports its version. GUI rendering is checked with the headless canvas. No new interactive desktop session was available for this phase.

Earlier validation runs below predate the optional D20 bias. Formatting also changes source hashes without changing equations; their archived metadata is preserved.

## Regional climates and development from fair starts

- **99 tests pass** with runtime warnings treated as errors: `MPLCONFIGDIR=/tmp/midgard-mpl MPLBACKEND=Agg .venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -q`. Added checks cover all profile centres, one altitude correction, seasonal continuity, location independence from the selected nest, one-sided portal cooling, reproducible continuing forcing independent of D20/duration, convective energy recharge/release budgets, dry/cold gates, and legacy initialization/diagnostic compatibility.
- Seasonal profiles, localized Tuomela cooling, weaker friction, independent continuing pressure forcing and rechargeable convection are implemented. The fixed all-grid circulation is disabled by default. See [the climate guide](docs/climate-and-weather.md) for equations, settings, profile values and limitations.
- Four final D20-20 forecasts completed: full-resolution Alba summer 72 h, preview KanThaiPan summer 120 h, preview Moravod/Waeland winter 72 h, and preview Alba summer 72 h with the upper-air source disabled. An earlier winter prototype completed 168 h. Every hourly field is finite; humidity, rain and convective energy are nonnegative; hourly precipitation matches accumulation changes; estimated convective precipitation never exceeds total precipitation. Measurements are in [climate-validation.json](docs/climate-validation.json).
- At initially clear, calm, dry interior cells, the full-resolution summer case develops thunder potential at h26 and gale-strength wind at h48. The wet-season case develops thunder potential at h27. The winter case develops blizzard-like conditions at h23 and gale-strength wind at h29. Criteria and exact before/after queries are in [weather-development.json](docs/weather-development.json), plotted in [weather-development.png](docs/weather-development.png). These tests establish possible fair-to-adverse transitions, not expected event frequency.
- Warm example: KanThaiPan `(16.5, 3.5)` starts at 21.29 °C, 60.0% RH, 6 km/h wind and zero rain; h29 has 19.47 °C, 26.21 km/h wind, 0.767 mm/h precipitation including an estimated 0.111 mm/h convective share, and thunder potential level 1.
- Full-resolution summer peak local wind is 89.43 km/h and peak hourly precipitation 6.58 mm/h. At h72 local edge pressure mismatch is 0.163 hPa RMS and outer pressure second-difference RMS is 0.0447 hPa. Maximum edge/interior winds are 72.58/76.85 km/h. These measures do not suggest growth confined to the nest edge; finite-resolution mismatch remains.
- The matched preview control starts with identical physical fields. At h72 pressure spatial spread is 3.61 hPa with the new source and 2.17 hPa without, versus 0.287 hPa initially. Both develop severe weather; the control actually receives more mean total precipitation (3.59 versus 2.90 mm). The source changes evolving systems, not simply rainfall severity. [Control measurements](docs/synoptic-control.json) compare physical fields; the enabled-source prototype predates the revised thunder diagnostic gate.
- Stronger pressure variation does not itself prove moving fronts. Full-resolution summer local pressure correlation between h24 and h72 is still 0.913, while its spatial spread increases from 1.03 to 3.63 hPa. Geographic forcing still favors persistent broad patterns. The new `front_strength` field diagnoses altitude-corrected temperature contrast, not confirmed frontal passage.
- Eight relevant layers (pressure plus the new climate/dynamics diagnostics and wind) render in all three views with a stable two-axes figure. Headless canvas checks cover the current plotting changes; no new interactive desktop session was exercised in this phase. The precipitation-type GIF has 21 frames. The pressure MP4 has 25 frames at 6 fps, duration 4.167 s, verified with ffprobe.
- Exact model source matching the final archives' model hash is preserved in experiments/climate_validation_model.py (`experiments/climate_validation_model.py`; local development artifact). The current source additionally fixes an isolated-domain seasonal initialization branch and updates its docstring. Production runs always supply regional climate and are unchanged by that correction. Stored archive hashes were not rewritten.

The 168-hour winter prototype reaches 160.93 km/h locally; the 120-hour wet-season run's wettest cell accumulates 440.45 mm. Excessive northern winds, persistent orographic rainfall, broad pressure-pattern persistence and event frequency remain calibration limitations. These numerical tests do not establish long-term statistical stability or resolve 3D convection, lightning, hailstones or visibility-limited blizzards. The earlier prototype uses the older thunder diagnostic rules; final examples use version 2's actual-convective-rain gate.

The sections below record earlier development stages and their then-current defaults.

## Weather transport, precipitation and issue-list viewer fixes

- 88 tests pass with runtime warnings treated as errors: `MPLCONFIGDIR=/tmp/midgard-mpl MPLBACKEND=Agg .venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -q`.
- Pressure and both wind components now undergo material advection, alongside temperature and humidity. A controlled pulse moves approximately 0.8 map units in two hours in a uniform 0.4-unit/hour carrier flow. The previous equations lacked this transport.
- Prescribed large-scale circulation supplies momentum; drag is half its previous value. Thermal pressure forcing is one quarter of its previous value, and pressure relaxation is 480 rather than 240 hours. These improve this reproduction but do not establish meteorological calibration or long-run cyclone generation.
- Convergence and signed terrain motion drive a reduced column lifting tendency. Condensation includes its latent heating in the saturation calculation, and evaporation cools the same column. Controlled tests cover water/latent-heat transfers, moist versus dry ascent, descending air, masked cells and supersaturation without overshoot.
- Open boundaries retain the incoming/outgoing acoustic split, extended to characteristic speeds `u_n ± c` when advection is present. Supercritical inflow/outflow uses the upstream state for both characteristics. The historical outgoing-pulse test retains its original drag, with background driving disabled, to preserve the existing 12-hour energy threshold.
- `runs/alba-autumn-1-dynamics-tuned` preserves the previous archive and provides a new 72-hour Alba/autumn/D20-1 preview. All hourly arrays are finite, humidity/rain are nonnegative, and hourly rain equals the change in accumulated precipitation within float32 storage tolerance. Internal steps are `[72,288,1152]`.

| Local-grid measurement | Previous boundary-corrected run | Tuned run |
|---|---:|---:|
| Pressure spatial correlation, hour 24 versus 72 | 0.878 | 0.345 |
| Pressure spatial standard deviation at hour 72 (hPa) | 1.960 | 0.735 |
| Mean wind at hour 72 (km/h) | 15.24 | 21.70 |
| Maximum preceding-hour precipitation at hour 72 (mm/h) | 0.175 | 2.057 |
| Area receiving at least 0.1 mm/h at hour 72 | 2.23% | 28.27% |
| Outer pressure second-difference RMS at hour 72 (hPa) | 0.358 | 0.065 |

The lower pressure correlation measures pattern change, not forecast skill. Pressure amplitude also declines, so movement should not be mistaken for self-sustaining storm generation. The new moist column defaults to 3,000 kg/m² versus the previous 1,000; precipitation changes reflect that scaling as well as the new lifting/latent physics.

- The new preview's 72-hour local mean accumulation is 7.95 mm; its wettest cell accumulates 122.57 mm. A separate full-resolution 24-hour autumn/D20-1 run (`runs/validation-dynamics-full-resolution`) completes `[24,96,384]` steps, with a 5.12 mm local mean and 151.84 mm local maximum. Peak local hourly precipitation reaches 9.99 mm/h on that finer grid. Rainfall remains sensitive to terrain resolution and needs climate calibration.
- A 72-hour Moravod/Waeland winter/D20-20 preview (`runs/validation-dynamics-fair-winter`) completes `[72,288,1152]` steps. Local mean accumulation is 0.80 mm, maximum accumulation 26.98 mm, and maximum hourly precipitation 0.67 mm/h. This is a different region/season as well as a different roll, not an isolated estimate of D20's effect.
- Both additional archives pass the same finite-field, nonnegative-moisture and hourly-accumulation checks. Full measurements and edge diagnostics are in `docs/dynamics-validation.json`, reproducible with `scripts/validate_weather_run.py`.
- `scripts/compare_weather.py` produces `docs/dynamics-comparison.png` and `.json` from the previous and tuned archives. The tuned directory contains a 25-frame continental pressure GIF (three-hour stride) and a 13-frame precipitation-type GIF (six-hour stride).
- Viewer tests verify rain/mixed/snow/hazard colors, archived snow thresholds, dry windstorms remaining dry, and cloud opacity increasing with coverage. Overlapping nests do not stack cloud alpha. Headless renders are saved as `docs/cloud_cover-preview.png`, `docs/precipitation-preview.png` and `docs/precipitation_type-preview.png`.
- The live Tk/Xvfb check was blocked by automatic approval review because the review service's usage limit was reached. The desktop's new Weather settings dialog has not been exercised on a live display during this change.

Climate calibration is still pending: the autumn preview reaches about 50 °C on the continental grid outside the local region, and the fair northern winter run reaches roughly -49 °C locally. The user's regional climate analogues, Tuomela heat sink, and weaker large-scale driving are reviewed in `docs/current-issues-review.md`; those proposed forcings have not been applied.

## Nested pressure/wind boundary correction

- Reproduced the growing alternating pressure and wind bands in `runs/alba-autumn-1` (autumn, D20 1, resolution multiplier 4). Independent fixed pressure and wind values over-constrained the coupled wave subsystem at nest faces.
- The boundary now combines the incoming pressure/normal-wind characteristic from the parent with the outgoing characteristic from the child. Tangential wind, temperature and humidity use parent inflow and child outflow. Parent spatial/time interpolation and the closed global disk are retained.
- 76 tests pass with runtime warnings treated as errors. New tests verify both characteristics on all exterior faces, actual FiPy constraint values, tracer/tangential-wind behavior through flow reversal, and outgoing-wave energy decay.
- A dry, unforced pressure/wind pulse grew to approximately 9.00 times its initial energy after 12 hours under the old conditions. With the correction it falls to 0.075 times its initial energy, with no significant intermediate growth. At 48 hours it is about 0.00094 times its initial energy.
- `runs/alba-autumn-1-boundary-fixed` repeats the original settings and extends the simulation to 72 hours. The original archive is preserved. At hour 24, local-grid outer-row pressure mismatch with its parent falls from 1.719 to 0.195 hPa RMS; alternating-edge pressure variation falls from 3.982 to 0.249 hPa (about 94%). Maximum local outer-row wind falls from 66.28 to 31.56 km/h; the corrected interior maximum is 29.81 km/h.
- At the continental-grid boundary, the hour-24 pressure mismatch falls from 2.425 to 0.735 hPa RMS and the edge-variation measure from 2.025 to 0.650 hPa. These measures quantify this reproduction; they are not universal error bounds.
- All five global-grid evolved fields are exactly unchanged through the original 24 hours, confirming that the numerical correction is confined to the one-way nested domains.
- A separate full-resolution autumn/D20-1 run completed 12 hours with synchronized steps `[12, 48, 192]`. Both it and the extended preview were checked for finite fields and nonnegative humidity/precipitation.
- `docs/boundary-comparison.png` shows identical grids at hour 24. Its JSON companion records the measurements and extended-run history. Rebuild both with `scripts/compare_boundaries.py runs/alba-autumn-1 runs/alba-autumn-1-boundary-fixed --hour 24`.

The edge-variation measure is the RMS of unscaled second pressure differences along the inward normal across the outer four cell rows/columns, after subtracting interpolated parent pressure. Different grid resolutions and terrain still produce some mismatch; this is an open boundary for the reduced linear pressure/wind equations, not a fully conservative two-way atmospheric nest.

## Extreme-weather indicators

- 73 automated tests pass with runtime warnings treated as errors: `MPLCONFIGDIR=/tmp/midgard-mpl MPLBACKEND=Agg .venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -q`.
- Controlled cases cover dry gales, snowfall phase/intensity thresholds, blizzards requiring both snow and wind, warm/moist precipitation needed for thunder signals, and stricter convergence/precipitation requirements for hail. Cold or cloudy weather alone does not trigger precipitation-dependent events.
- All simultaneous indicators are retained. The overview selects the strongest signal with a documented tie order. Ordinal fields are saved as integer categories and use discrete map legends.
- Masked disk cells have no indicators; horizontal derivatives avoid artificial convergence from zero-valued cells outside the rim. Coordinate scaling preserves convergence in inverse hours.
- Legacy archives gain indicators in memory without modifying any archive files or original weather arrays. Point diagnoses use interpolated weather and archived rules when present, rather than interpolating category codes; tests cover mixed-temperature cell boundaries and changed archived thresholds.
- A new full-resolution three-hour run is saved at `runs/weather-indicators-alba-summer-d20-10`. All five evolved fields at hours 0–3 on all three grids are **exactly equal** to the corresponding frames in the earlier `runs/tilt-clouds-alba-summer-d20-10` run. Diagnostics do not change weather evolution.
- Indicator layers render in all three views; a controlled two-frame GIF verifies that the categorical overview changes with the underlying conditions.
- The existing 48-hour winter archive exports to `runs/weather-indicators-winter.gif` and `.mp4`. Each contains 49 frames; ffprobe reports 8.167 seconds at 6 fps for the MP4.
- An isolated Tk/Xvfb check exercised all seven indicator layers, legacy and newly generated archives, point signals, and visibility of the indicator panel and timeline. The screenshot is `runs/weather-indicators-viewer.png`; the temporary display was used without interacting with the user's desktop.
- Scanning existing summer and winter archives found strong wind, thunderstorm-potential and light snow/blowing-snow signals. Neither sampled archive triggered hail. Controlled test cases exercise moderate/high blizzard and hail signals; no events were forced into real runs just to demonstrate them.

These are campaign indicators, not resolved phenomena or calibrated probabilities. Thunder/hail lack vertical instability and updraft diagnostics; blizzard indicators lack visibility, snowpack and a duration test. Snowfall is water equivalent partitioned by endpoint temperature, not snow depth. The underlying atmosphere's existing calibration limitations remain.

## Seasonal tilt and cloud feedback

- 59 automated tests pass with runtime warnings treated as errors: `MPLCONFIGDIR=/tmp/midgard-mpl MPLBACKEND=Agg .venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -q`.
- Geometry checks verify a circular path with seasonal plane tilt and centre height, longer summer days, shorter winter days, a below-disk interval in both seasons, and at least 61 consecutive days of northern polar darkness. Zero tilt retains the former vertical orbit.
- Isolated FiPy domains demonstrate less warming under clouds by day and less cooling under clouds at night, without condensation or transport confounding the comparison. The radiation helpers retain clear-sky behavior when disabled and do not turn insulation into a constant nighttime heat source.
- Cloud cover is bounded from 0 to 1, transmitted light never exceeds clear-sky light, and the three grids save synchronized solar diagnostics. Dawn/dusk quadrature resolves the transition in local darkness separately from mean light.
- `runs/tilt-clouds-alba-summer-d20-10` completed 24 hours at full resolution and 110 km/unit, with internal steps `[24, 129, 430]`. Active-cell temperature range over the run: approximately -19.88 to 35.52 °C.
- `runs/tilt-clouds-waeland-winter-d20-1` completed 48 hours at preview resolution, with internal steps `[48, 192, 906]`. Active-cell temperature range: approximately -52.02 to 50.79 °C. Extreme temperatures over the unmapped ocean remain a calibration limitation; this is not a validated physical atmosphere.
- Every archived array in both runs is finite; humidity is nonnegative; cloud cover and shaded sunlight remain bounded. Both clear-sky and shaded sunlight are exactly zero whenever the sun is below the disk. The northern `(0, 42)` point remains dark throughout the winter archive, while the summer archive has daylight there at 19:00.
- Legacy solar archives still query their original untilted orbit: the earlier summer sample remains dark at 19:00. Missing tilt/cloud settings load as disabled, and older archives retain only their available layers.
- Tk GUI checks on an isolated Xvfb display exercised all three new layers, cloud/daylight summaries, saved settings, legacy compatibility, resetting defaults, visible dialog controls and forwarding settings into generation. Screenshots: `runs/tilt-clouds-viewer.png`, `runs/tilt-clouds-settings.png`.
- Updated geometry and cloud-response figures are in `docs/solar-cycle.png` and `docs/cloud-feedback.png`. The cloud comparison holds temperature at the annual baseline to isolate radiation; it is not a simulated temperature forecast.
- Surface-sunlight GIF and MP4 exports both contain 25 frames: `runs/tilt-clouds-surface-sunlight.gif` and `.mp4`. The MP4 duration is 4.167 seconds at 6 fps, checked with ffprobe.

Cloud cover remains a relative-humidity proxy. It has no independent condensate, optical-depth or cloud-height evolution. The 23.5° tilt, coupled orbit lift, 65% full-cloud shading and 60% full-cloud nighttime insulation are configurable fantasy-model defaults. A cloud-adjusted annual energy balance and cloudy seasonal spin-up are not yet calibrated.

## Earlier sun and day/night integration (before tilt/cloud feedback)

- 50 automated tests pass with runtime warnings treated as errors: `MPLCONFIGDIR=/tmp/midgard-mpl MPLBACKEND=Agg .venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -q`.
- Tests verify east-to-west motion in a vertical circle, exact zero light below the disk, the finite smooth footprint, annual motion, and at least 61 consecutive days of northern winter darkness at `(0, 42)` with the defaults.
- An isolated dry FiPy domain matches the implicit temperature-response formula during daylight and darkness. Land heats and cools faster than water; temperature does not reset at sunset.
- The three grids save illumination at their shared hourly clock, and point queries evaluate the same sun at exact world coordinates. Coarse and fine source quadrature agree within the tested tolerance.
- A full-resolution 24-hour Alba/Chryseia summer run, D20 17, completed at 110 km/unit: `runs/solar-alba-summer-d20-17`. CFL substeps were `[24, 123, 420]`; all archived fields are finite and humidity is nonnegative.
- A preview-resolution 48-hour Moravod/Waeland winter run, D20 1, completed: `runs/solar-waeland-winter-d20-1`. CFL substeps were `[48, 192, 883]`; all archived fields are finite and humidity is nonnegative. The point `(0, 42)` receives no light in any saved frame.
- Both runs have exactly zero light on all grids at every saved clock hour from 18:00 through 06:00. The winter stress run nevertheless reaches about 59 °C over the unmapped southern ocean near `(8, -104)`, following condensation of initially supersaturated air. This exposes a calibration limitation of the reduced moisture/latent-heat system; numerical completion is not evidence of plausible global weather. The local northern grid stays much colder.
- Solar layers render in all three views. Older archives without solar fields still query and render, and the GUI offers only their available layers.
- The Tk viewer was exercised on an isolated Xvfb display: daylight/night queries, sun settings, forwarding settings to generation, restoring settings on saved-run load, and legacy layer fallback. The timeline now reserves space before the expanding canvas so wrapped summaries do not clip its controls. Screenshots: `runs/solar-viewer-preview.png`, `runs/solar-settings-preview.png`.
- Sunlight GIF and MP4 exports each contain 25 frames: `runs/solar-alba-sunlight.gif` and `.mp4`. The MP4 is 4.167 seconds at 6 fps, verified with ffprobe.
- `docs/solar-cycle.png` is generated directly from the illumination implementation by `scripts/preview_sun.py`. Its daylight-duration panel samples every 15 minutes at fixed seasonal position for each day.

These checks establish implementation behavior, not physical validity. The orbit is a configurable fantasy rule with a 12-hour maximum visible arc; the default southern daylight pattern and all temperature/rainfall amplitudes need lore calibration. Cloud attenuation and albedo feedback are not implemented.

## Earlier integrated version (before solar forcing)

- 37 automated tests pass (`.venv/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v`).
- Every configured party region was constructed and advanced with synchronized global, continental and local clocks.
- A seven-day KanThaiPan winter run with D20 1 completed at preview resolution. This stress test used the earlier 100 km/unit scale; the final default is 110 km/unit.
- The final scale has a dedicated test: the 90-unit reference-map width is exactly 9,900 km, and local cells are 27.5 km wide.
- Independently constructed simulations with identical settings reproduced all five evolved fields to 1e-12 in a short run.
- D20 1 versus D20 20 was checked for stronger pressure disturbances, greater initial wind, wetter air, and subsequent precipitation. Severity is an initial bias; later weather is allowed to evolve.
- A regression test reproduces negative tracer concentrations during a boundary flow reversal without the FiPy boundary-coefficient refresh, and passes with the fix.
- Closed-disk faces carry zero advective and diffusive transport. A uniform low-humidity tracer survives material advection.
- Hourly precipitation increments match accumulated precipitation; unavailable times and outside-disk point queries are rejected.
- GUI generation, source-atlas viewing, point queries, timeline controls, saved-run loading and MP4 export were exercised on an isolated Xvfb display. The weather summary and timeline were checked for visibility.
- All seven layers in all three map views render without accumulating Matplotlib axes.
- GIF exports were checked for multiple frames, and MP4 exports were checked with ffprobe.

The regression suite establishes software behavior and numerical checks, not meteorological validity. The model remains a reduced fantasy atmosphere with inferred terrain elevations. The final 24-hour sample and its animations are in `runs/demo-alba-summer-d20-17*`; settings, physical scale, numerical versions and source hashes are recorded with the run.
