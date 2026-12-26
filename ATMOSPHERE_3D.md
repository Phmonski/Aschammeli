# Experimental local 3D atmosphere

Aschammeli runs a standalone local atmosphere with ERF. The standard forecast
uses a prescribed sounding for its lateral boundaries. The experimental
parent-driven nests described below use boundary data from a larger ERF run.

## Build and run

The CPU build needs Git, CMake, a C++17 compiler, a Fortran compiler, and MPI.
On Debian/Ubuntu the additional build packages are `build-essential cmake git
gfortran libopenmpi-dev openmpi-bin`. Install those through your usual package
manager. No system installation is performed by the build script.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/build_erf.py --jobs 8

# Small reproducible demonstration, six simulated hours
.venv/bin/python aschammeli.py run-3d \
  --centre-x 0 --centre-y 0 --season summer --sounding storm \
  --width-km 64 --spacing-km 2 --levels 48 --hours 6 --ranks 1 \
  --output runs/local-storm
.venv/bin/python aschammeli.py view-3d runs/local-storm
```

Use `--sounding fair` with a different output directory for a control. The full
prototype defaults are 240 × 240 km, 2 km spacing, 64 layers, a 24 km top, six
hours, and four MPI ranks. Benchmark a short run with `--hours 0.16666666666666666`
before running the full default domain. Durations must resolve to whole seconds.
The selected region's centre is used when no centre is supplied. Coordinates are
Midgard map coordinates, not kilometres. Domains crossing the world rim are rejected.

Open the desktop launcher with `bash launch.sh`. Enter a forecast centre in
Midgard map coordinates or use the centre of a predefined region. Open saved
forecasts with `bash launch.sh view-3d RUN_DIRECTORY`.

- **Map** shows the lowest model layer or a horizontal slice at an altitude
  above mean sea level (MSL). Click to select an atmospheric column.
- **Cross-section** shows the east–west or north–south section through that
  column using the model's terrain-following heights.
- **3D** places those slices above the terrain in a rotatable view. Choose
  **Cloud water and ice** to see a sample of cloud cells with at least
  0.05 g/kg of condensate. The dashed line marks the selected altitude along
  the cross-section. Axis labels show physical distances.

Use the timeline to scrub or play the saved frames. **Point profile** shows
temperature, humidity, and three-component wind at the nearest saved 3D time.
Surface and 3D output can have different cadences. The viewer selects the
nearest recorded time when switching between them.

```sh
# Review prepared inputs, then execute them
.venv/bin/python aschammeli.py run-3d --prepare-only --output runs/prepared-local
.venv/bin/python aschammeli.py run-3d --prepared runs/prepared-local

# Resume the latest completed checkpoint; hours is the total end time
.venv/bin/python aschammeli.py run-3d --resume runs/local-storm --hours 7

.venv/bin/python aschammeli.py query-3d runs/local-storm \
  --x 0 --y 0 --seconds 3600 --altitude-m 3000
.venv/bin/python aschammeli.py query-3d runs/local-storm \
  --x 0 --y 0 --seconds 3600 --profile
.venv/bin/python scripts/erf/validate_atmosphere.py runs/local-storm
```

Ctrl-C or the GUI Cancel button terminates the engine and preserves completed
output. Import runs independently of progress reporting. Only confirmed complete
native writes enter the archive. A restart retains the original grid, physics,
sounding, seed and output cadence; MPI rank count and end time may change.
The archived `engine/` copy is used for restart. A newer installed engine is not
silently substituted. Do not remove `engine/` or native checkpoints if restart
is required.

## Physics and boundaries

ERF and AMReX commits are locked in `native/erf/lock.json`; NetCDF is a separate
Python dependency. `scripts/build_erf.py` installs guarded problem-adapter hooks
and records source and binary hashes. It is safe to rerun against that pinned
checkout. The standard atmosphere CLI uses a single-level CPU/MPI forecast.
The regional calibration drivers below use ERF's two-level CPU/MPI grid.

The compressible, nonhydrostatic solver evolves dry-air density, potential
temperature, all three velocity components, and six water species. WSM6 supplies
vapour, cloud water, cloud ice, rain, snow and graupel. The pinned ERF **YSUNew**
implementation is used: the older `YSU` implementation aborts for unstable
boundary layers. MOST provides surface momentum exchange, with mapped land/sea
classification, 0.1 m land roughness and Charnock sea roughness. Smagorinsky supplies
horizontal mixing. Cumulus parameterization is disabled.

Vertical interfaces follow `top × (k / levels)^1.4` before terrain fitting.
The lower boundary is impermeable; an upper Rayleigh layer damps vertical motion
in the top 6 km. ERF selects dynamical and acoustic timesteps. The adapter only
caps dynamical steps at output deadlines and the requested maximum; it does not
increase a CFL-limited step. `--cfl` and `--max-timestep-s` support sensitivity
checks. A small I/O hook prevents ERF's early-output tolerance from moving snapshots
off their requested times.

Initial profiles are explicit, reproducible and hydrostatically balanced by ERF.
They share a 6.5 K/km tropospheric lapse rate and an isothermal upper atmosphere;
moisture and wind shear distinguish fair and storm soundings. A finite, seeded
2 K potential-temperature perturbation initiates a disturbance. For `--sounding
d20`, D20 interpolates initial moisture and winds. The continuing boundary
sounding uses a fixed D20 reference of 10; D20 never adjusts later heating,
cooling or physical constants. Explicit `fair` and `storm` choices ignore D20.

Incoming scalars and winds use the boundary sounding. Outgoing scalars are
extrapolated; hydrostatic sounding pressure supplies the external pressure
reference. This pressure outlet can reflect waves and needs further boundary
sensitivity work. It avoids the mean-pressure drift found with unconstrained
extrapolated pressure. It is **not** a dynamically coupled regional environment.
A restart hook preserves the hydrostatic base-state ghost cells stored in modern
checkpoints instead of replacing them with extrapolated values.

Map distances and elevations are converted to SI at the engine boundary.
`--turning-rate-s` defaults to `0.18 / 3600` per second, preserving clockwise
fantasy turning. At the default map scale the 2 km atmospheric grid overlays
interpolated **27.5 km geography**; it does not create new terrain detail.

Seasonal targets, the existing fantasy sun and cooling-only Tuomela forcing
become recorded lower-atmosphere temperature tendencies, tapered as
`exp(-height_above_ground / 1000 m)`. Land and water retain different heating and
relaxation rates. This is prescribed thermal forcing, not radiative transfer or
a soil/ocean energy model. MOST sensible and moisture fluxes are currently
adiabatic (zero); heating is applied through the explicit volume source. There
is no interactive surface evaporation or soil-water model. Legacy pressure
forcing, convective-energy proxies and ongoing D20 biases are unused.

## Archive and interpretation

Format 2 uses atomic compressed NetCDF snapshots with explicit units, simulation
times, backend identity, provenance and `(time, z, y, x)` atmospheric fields.
`height_msl` contains physical height for every cell. Surface snapshots are every
300 s; volumes and native checkpoints are every 900 s by default. Cell-centred
winds are exported for viewing. Version-1 archives still open without conversion.

Pressure is **absolute pressure in Pa**, separate from the old pressure anomaly.
Temperatures are stored in kelvin and displayed in Celsius. Surface air fields
are the **lowest model layer**, not standard 2 m temperature or 10 m wind.
Altitude interpolation does not extrapolate below the first cell, below terrain,
or above the model column. Outside-domain queries are rejected.

Accumulated surface fallout is retained in double precision. Interval rain rates
use actual time differences; hourly precipitation is the difference between
accumulations exactly one hour apart. Frozen fallout is liquid-water equivalent.
`thunder_potential` and `hail_potential` are uncalibrated mixed-phase/updraft
indices, not simulated lightning or hailstones.

`diagnostics.json` reports runtime, sampled engine-process peak RSS, disk use,
water-species extrema, precipitation and budget estimates. Native logs are kept.
`native/mass_fluxes.csv` records ERF's acoustic-substep averaged continuity flux;
`native/boundary_fluxes.csv` reconstructs water/enthalpy exchange at native faces
every dynamical step. Water and energy residuals still include reconstruction
and source-quadrature errors. Energy also omits surface stress work, sponge work
and unresolved diffusion fluxes. They must not be described as exact discrete
conservation errors. The runtime includes conversion; peak RSS is sampled and
excludes converter peaks. Disk totals include native output and checkpoints.

## Validation and remaining gates

Run the local storm sensitivity cases to distinguish cell spacing from distance
to the lateral boundaries. The default experiment uses a 64 km domain with 2 km
cells, a 96 km domain with 2 km cells, and a 64 km domain with 1 km cells. All three
share a prescribed sounding and the same physical location of the initial warm
perturbation. The common 32 km interior can be compared on the same 2 km grid.

```sh
for trial in baseline wider-domain finer-cells; do
  .venv/bin/python scripts/erf/calibrate_atmosphere.py run "$trial" \
    --output "runs/erf-sensitivity/$trial"
done
.venv/bin/python scripts/erf/calibrate_atmosphere.py inspect \
  runs/erf-sensitivity/baseline runs/erf-sensitivity/wider-domain \
  runs/erf-sensitivity/finer-cells --core-km 32 \
  --output runs/erf-sensitivity/summary.json
```

The inspection reports precipitation close to the domain edges and compares
accumulated fallout, pressure changes and wind changes in the shared interior.
It also works with existing 3D archives. Use `--through-seconds` for a specific
saved time and `shorter-timestep` for a separate time-step sensitivity case.
The `lateral-sponge` trial adds a 12 km zone at each lateral edge where ERF
gradually damps perturbations toward the background sounding. The trial uses an
experimental input deck. Use `--sponge-strength` to set the damping rate in
inverse seconds. Its dry mass, moisture and energy budgets omit terms from the
sponge.

See [ATMOSPHERE_3D_VALIDATION.md](ATMOSPHERE_3D_VALIDATION.md) for measured results.
The test commands are:

```sh
.venv/bin/python -m unittest discover -s tests -v
MIDGARD_TEST_ERF=1 .venv/bin/python -m unittest tests.test_atmosphere -v
.venv/bin/python scripts/erf/verify_erf.py dry-bubble --ranks 4 --output runs/verify-dry
.venv/bin/python scripts/erf/verify_erf.py moist-bubble --ranks 4 --output runs/verify-moist
.venv/bin/python scripts/erf/verify_erf.py supercell --ranks 4 --output runs/verify-supercell
.venv/bin/python scripts/erf/verify_erf.py density-current --output runs/verify-density
.venv/bin/python scripts/erf/verify_erf.py hydrostatic --output runs/verify-rest
.venv/bin/python scripts/erf/verify_erf.py tracer --resolution 32 --output runs/verify-tracer32
.venv/bin/python scripts/erf/verify_erf.py tracer --resolution 64 --output runs/verify-tracer64
```

The verification runner preserves the input deck, actual command, provenance,
log and result measurements. Completing a canonical case is not by itself a
quantitative comparison with its published reference solution. The cases follow
[ERF's verification documentation](https://erf.readthedocs.io/en/latest/Verification.html).

The supercell command uses ERF's published three-dimensional `SuperCell_3D`
setup for a one-hour check at 2 km horizontally and 500 m vertically. It keeps
the canonical sounding, wind shear, warm bubble, and Kessler microphysics, with
Midgard forcing disabled. The report records saved updraft maxima and surface
rain at least 20 km inside the domain. The published calculation uses 250 m
cells and a 0.5-second timestep, so use this run as a qualitative interior-storm
test. [ERF model paper, §4.1.4](https://arxiv.org/html/2412.04395v2#S4.SS1.SSS4)

Run the staged storm experiment after the supercell check. It samples the
benchmark's initial background sounding and uses it to initialize the storm
through Midgard's terrain-aware input path. All four stages use the same
128 km footprint, open lateral faces, slip-wall model lid, warm bubble and
Kessler microphysics.
The stages run the flat control, add the Midgard terrain, enable its prescribed
thermal sources, and refine the central 64 km to 2 km inside a 4 km outer grid.

```sh
.venv/bin/python scripts/build_erf.py --prefix build/erf-supercell-stages --jobs 6
.venv/bin/python scripts/erf/test_midgard_supercell.py \
  --engine-path build/erf-supercell-stages/bin/erf_exec \
  --benchmark runs/verify-supercell --world runs/native-uniform-fine \
  --top-boundary SlipWall \
  --output runs/midgard-supercell-stages --ranks 4 --jobs 2
```

The stage summaries measure rain in the common 64 km footprint, the central
32 km, and the 8 km strip along the outside of the parent domain. They also
track horizontal wind in the top-layer cells along the outer edges. Use
`--top-boundary HO_Outflow` to reproduce the benchmark's original lid with
these settings. Run `--case midgard-sounding` in a separate output directory
to repeat the nested stage with the `--world` archive's initial sounding.

Full conservative moist-energy budget closure, quantitative reference-solution
comparisons and broader terrain/boundary/refinement studies remain acceptance
gates. Do not infer week-long or overnight performance from short benchmarks.

### Testing storm boundaries

Use the completed `midgard-sounding` case as the undamped control. The boundary
experiment holds the 128 km parent, 2 km fine spacing, sounding, and terrain
fixed. It tests damping in the upper 6 km with a centered 64 km nest, a 64 km
nest shifted northeast, and an 80 km nest extended to the east and north. A
shifted control with the warm bubble disabled measures precipitation from the
background atmosphere and boundaries. A separate shifted run repeats the storm
with a 12 km lateral sponge on each outer parent edge. Another shifted run
uses weaker upper damping to compare its effect on wind and pressure drift.
The experimental `--case shifted-pressure-anchor` enables the sounding-based
pressure boundary. The tested Kessler nest stopped in the first boundary fill
with that adapter.

```sh
.venv/bin/python scripts/erf/test_erf_storm_boundaries.py \
  --reference runs/midgard-supercell-stages/sounding-check/midgard-sounding \
  --engine-path build/erf-supercell-stages-fixed/bin/erf_exec \
  --output runs/erf-storm-boundaries
.venv/bin/python scripts/erf/test_erf_storm_boundaries.py \
  --reference runs/midgard-supercell-stages/sounding-check/midgard-sounding \
  --engine-path build/erf-supercell-stages-fixed/bin/erf_exec \
  --output runs/erf-storm-boundaries --report
```

The runner checks the archived input and executable checksums before making the
new cases. The report compares the recorded updraft track, rain across the
refinement interface, and changes in upper-edge winds from their initial
values. Each case runs on one CPU rank.

### Regional boundaries for the shifted storm

A 256 km ERF run supplies velocity, density, potential temperature, water
vapour and cloud water to all four sides of the original 128 km local domain.
The local grid retains its shifted 2 km nest. Run the evolving and frozen
controls from the same boundary snapshots to isolate the effect of parent
evolution. The regional run uses the same 4 km grid spacing as the local
outer grid and writes boundary-source volumes every 120 seconds.

```sh
.venv/bin/python scripts/build_erf.py --prefix build/erf-regional-replay --jobs 4
engine=build/erf-regional-replay/bin/erf_exec
.venv/bin/python scripts/erf/test_erf_regional_storm.py parent --engine-path "$engine" \
  --output runs/erf-regional-storm --ranks 4
.venv/bin/python scripts/erf/test_erf_regional_storm.py replay --engine-path "$engine" \
  --output runs/erf-regional-storm
.venv/bin/python scripts/erf/test_erf_regional_storm.py native --engine-path "$engine" \
  --output runs/erf-regional-storm --ranks 4
.venv/bin/python scripts/erf/test_erf_regional_storm.py report --engine-path "$engine" \
  --output runs/erf-regional-storm
```

Both replay cases prescribe parent states on all lateral faces, including
where air is leaving the domain. The report compares their dry-air mass
change with the corresponding square in the regional parent. It also
measures rain near the lateral edges, peak rainfall in the fine nest, and
interior updrafts. Keep each replay directory together with its boundary
files and the parent volume manifest. The native comparison moves the physical
boundary out to the 256 km region and places the same 2 km nest directly in
that grid.

### Short weather calibration

The short calibration uses the live 256 km regional grid with its shifted
2 km nest. The cases run a fair WSM6 sounding with zero bubble amplitude,
Midgard's storm sounding with WSM6, and the sampled supercell sounding with
WSM6. The one-hour report also reads the archived Midgard Kessler control.
The storm pair uses the same 3 K trigger. Wind percentiles use the lowest
model layer, about 250 m above ground.

```sh
.venv/bin/python scripts/erf/test_erf_weather_calibration.py \
  --output runs/erf-short-weather-calibration --ranks 4 --jobs 3
.venv/bin/python scripts/erf/test_erf_weather_calibration.py \
  --output runs/erf-short-weather-calibration --case midgard-strong-trigger-wsm6 \
  --ranks 4 --seconds 2400
.venv/bin/python scripts/erf/test_erf_weather_calibration.py \
  --output runs/erf-short-weather-calibration --report
```

The shorter sensitivity changes Midgard's warm bubble from 3 K to 5 K.
The report compares the two amplitudes over their common first 40 minutes.

For the first longer fair-weather pilot, keep the same grid and compare
pressure, dry-air mass, accumulated precipitation and wind spread through
six simulated hours. The driver writes checkpoints every 30 simulated
minutes. Use the same executable for any endpoint or restart comparison.

```sh
.venv/bin/python scripts/erf/test_erf_weather_calibration.py --case fair-wsm6 \
  --seconds 21600 --output runs/erf-fair-six-hour --ranks 4 --jobs 1
.venv/bin/python scripts/erf/test_erf_weather_calibration.py --case fair-wsm6 \
  --seconds 21600 --output runs/erf-fair-six-hour --report
```

To start the pilot from the short run's latest completed checkpoint, use the
continuation command below in place of the fresh run. The new directory links
the saved snapshots through the restart time and records the remaining steps.
Keep the original archive alongside it.

```sh
.venv/bin/python scripts/erf/test_erf_weather_calibration.py \
  --continue-from runs/erf-short-weather-calibration/fair-wsm6 \
  --seconds 21600 --output runs/erf-fair-six-hour --ranks 4
```

Run the supercell benchmark to three simulated hours to follow rainfall as
the storm moves across the region. The report measures the strongest
ten-minute accumulation and regional updraft, with the position and grid
spacing available in `summary.json`.

```sh
.venv/bin/python scripts/erf/test_erf_weather_calibration.py \
  --continue-from runs/erf-short-weather-calibration/benchmark-wsm6 \
  --seconds 10800 --output runs/erf-benchmark-three-hour --ranks 4
.venv/bin/python scripts/erf/test_erf_weather_calibration.py --case benchmark-wsm6 \
  --seconds 10800 --output runs/erf-benchmark-three-hour --report
```

### Initial-condition predictability

Use the short calibration archive and its recorded ERF executable to run
paired forecasts with fixed boundary conditions. The driver adds 0.10 K
to the fair and Midgard storm triggers and tests both signs for the
benchmark storm. It runs the fair pair to 90 minutes, the benchmark pairs
to 60 minutes and the Midgard storm pair to 40 minutes. A ten-minute
benchmark repeat checks numerical reproducibility. The fair control
continues from the archived one-hour checkpoint.

```sh
.venv/bin/python scripts/erf/test_erf_predictability.py \
  --output runs/erf-predictability --ranks 4 --jobs 3
.venv/bin/python scripts/erf/test_erf_predictability.py \
  --output runs/erf-predictability --report
```

The report includes 3D difference energy inside the nest and horizontal
wind vector RMSE near 250 m. It tracks agreement for ten-minute rain
accumulations at 4, 12 and 28 km scales. The test-specific thresholds are
1 m/s wind RMSE and a rain fractions skill score below 0.8, each sustained
across two successive samples. Lead times apply to these initial soundings,
perturbations and fixed boundary forcing.

After both storm members have been continued to three hours, compare their
full archives with the continued control selected explicitly.

```sh
.venv/bin/python scripts/erf/test_erf_predictability.py --report \
  --member benchmark-warm --through-seconds 10800 \
  --control runs/erf-benchmark-three-hour/benchmark-wsm6 \
  --output runs/erf-predictability-three-hour
```

### Longer ensemble and Earth observations

The longer ensemble compares six-hour fair control and warm-perturbed runs,
three Midgard storm triggers from 3 to 5 K, and the two archived three-hour
benchmark storm members. The Midgard storm members share the same background
sounding, WSM6 physics, lateral damping and nest. The runner continues existing
checkpoints for the fair member and the 3 and 5 K storms. The 4 K run starts
from the initial sounding.
The separate 4 K lapse-rate member cools the atmosphere aloft by up to 1.6 K
at 2 km, tapering to zero by 4 km with the surface temperature, moisture and
winds held fixed. This tests lower-atmospheric stability at the same trigger
strength.

```sh
.venv/bin/python scripts/erf/calibrate_erf_ensemble.py --output runs/erf-earth-ensemble \
  --cores 0,1,2,3 4,5,6,7
.venv/bin/python scripts/erf/calibrate_erf_ensemble.py --output runs/erf-earth-ensemble \
  --lapse-probe 8,9,10,11
.venv/bin/python scripts/erf/calibrate_erf_ensemble.py --output runs/erf-earth-ensemble \
  --download-observations
.venv/bin/python scripts/erf/calibrate_erf_ensemble.py --output runs/erf-earth-ensemble \
  --report
```

The two MPI jobs require disjoint core lists in Open MPI's logical-core
numbering. The report compares three-hour storm rain totals in nominal 4 km
cells over 128 km squares. It uses DWD RADOLAN radar and gauge estimates
from five documented events and holds Mammendorf out of the trigger fit.
It also compares six-hour fair runs with the dry subset of the first 15
August 2026 morning windows near Lindenberg. NOAA IGRA soundings provide
individual wind observations near the model's lowest layer, about 250 m
above ground. The report retains the event windows, measured quantities
and source file hashes alongside its plots.

### Dry lateral-boundary test

Run the pressure-pulse benchmark to compare Midgard's sounding-anchored
outlet with ERF's `Outflow` and `Open` treatments. Each 64 km test uses the same
flat dry atmosphere, pulse and probe as the centre of a padded 112 km reference
domain. The result reports the direct pressure signal and the later difference
from the wide reference at the shared probe. The ratio of those amplitudes is
a diagnostic for comparing the three traces under the same test conditions.

```sh
.venv/bin/python scripts/build_erf.py --prefix build/erf-boundary --jobs 4
.venv/bin/python scripts/erf/check_erf_boundaries.py \
  --engine-path build/erf-boundary/bin/erf_exec --output runs/erf-boundary-pulse
```

### Driving the local grid from a 3D parent

This experiment interpolates 4 km ERF snapshots onto the lateral faces of a
2 km ERF domain. It uses the same terrain-following levels in parent and child.
The native boundary reader interpolates in time and supplies density, potential
temperature, winds, water vapour and cloud water. Replay uses the west face for
the dry pulse and the west and south faces for the wet storm. The frozen control
uses the same boundary treatment and holds the parent fields at their initial
values for the whole run.

```sh
.venv/bin/python scripts/build_erf.py --prefix build/erf-coupling --jobs 4
engine=build/erf-coupling/bin/erf_exec
.venv/bin/python scripts/erf/test_erf_parent.py parent dry --engine-path "$engine" \
  --output runs/parent-dry
.venv/bin/python scripts/erf/test_erf_parent.py replay dry --engine-path "$engine" \
  --parent runs/parent-dry --reference runs/erf-boundary-pulse/summary.json \
  --output runs/replay-dry

reference=runs/erf-sensitivity/baseline
.venv/bin/python scripts/erf/test_erf_parent.py parent wet --engine-path "$engine" \
  --reference "$reference" --output runs/parent-wet
.venv/bin/python scripts/erf/test_erf_parent.py replay wet --engine-path "$engine" \
  --parent runs/parent-wet --reference "$reference" --output runs/replay-wet
```

The wet replay compares rain coverage, updrafts and changes within the shared
32 km interior with the fixed-sounding archive. Keep the replay directory
together with its boundary files to rerun or restart the numerical cases.

Run the outlet control with the same wet parent and reference. It keeps the
hydrostatic sounding pressure on the east and north outlets while replaying
the parent on the west and south.

```sh
.venv/bin/python scripts/erf/test_erf_parent.py replay wet --engine-path "$engine" \
  --parent runs/parent-wet --reference "$reference" \
  --outlet-anchor --through-seconds 3600 --output runs/replay-wet-anchored
```

For a replay as long as the reference storm, omit `--through-seconds`. To
extend an existing first-hour control from its checkpoint, keep the parent
boundary series through the new end time and resume the chosen child archive.

```sh
.venv/bin/python aschammeli.py run-3d \
  --resume runs/replay-wet-anchored/time_varying_parent --hours 2
```

Use `--parent-outlets` to compare two runs with the same evolving west and
south inflow. Both use the parent pressure on the east and north outlets. The
replay interpolates the parent Exner pressure anomaly in time and adds it to
the hydrostatic profile at each child ghost cell's height. The second run also
multiplies the outlet pressure by target dry-air mass divided by current child
dry-air mass at the start of each coarse step. The target follows the relative
mass change in the parent's central 64 km square. Any change in the local air
mass still occurs through ERF's continuity fluxes.

```sh
.venv/bin/python scripts/erf/test_erf_parent.py replay wet --engine-path "$engine" \
  --parent runs/parent-wet --reference "$reference" \
  --parent-outlets --jobs 2 --output runs/replay-wet-parent-outlets
```

To run a single feedback sensitivity, pass `--mass-feedback-gain`. A gain of
3 raises the target-to-current mass ratio to the third power before applying
it to the outlet pressure.

### Testing ERF's native nest

The native nesting test uses a centred 64 km region at 2 km spacing inside a
128 km domain at 4 km spacing. The two levels share the 48 vertical layers and
the dynamical timestep. Each level samples Midgard's surface forcing at its
own cell centres. ERF applies the sounding boundary on the outer grid and
handles the interior coarse–fine interface with its two-way coupling.

The uniform reference uses 2 km spacing throughout the same 128 km domain.
It shares the storm sounding, warm perturbation, and terrain sampling with the
nest. Compare the same 64 km footprint and its central 32 km across both runs.
The nested archive exposes the fine level and retains both native levels for
the parent-domain budget.

```sh
.venv/bin/python scripts/build_erf.py --prefix build/erf-native-nesting --jobs 6
engine=build/erf-native-nesting/bin/erf_exec
reference=runs/erf-sensitivity/baseline
.venv/bin/python scripts/erf/test_erf_nesting.py nested --engine-path "$engine" \
  --reference "$reference" --output runs/native-nest
.venv/bin/python scripts/erf/test_erf_nesting.py uniform-fine --engine-path "$engine" \
  --reference "$reference" --output runs/native-uniform-fine
.venv/bin/python scripts/erf/calibrate_atmosphere.py inspect \
  runs/native-uniform-fine runs/native-nest "$reference" --core-km 32 \
  --output runs/native-nest-comparison.json
```

## Roadmap for the 3D web release

The first web release will use a 3D forecast from the regional atmosphere
through the local storm domain. Start with one playable region to verify the
forecast and measure the cost on the target server.

1. **Test the lateral boundary.** Let a dry pressure pulse leave a flat domain
   and compare the pressure and wind that return to the shared interior with
   those in a wider reference run. Repeat the wet storm case after changing the
   boundary treatment. Compare rain near the edges and in the interior, since
   the tested damping layers reduced storm updrafts as well as edge rain.
2. **Drive the local grid from a coarser 3D region.** Supply evolving pressure,
   temperature, moisture and winds from the same regional forecast. Check that
   the fields stay consistent where they cross the boundary and that storms
   can enter and leave a padded local domain.
3. **Calibrate the storm forecasts.** Compare fair, frontal rain and convective
   cases across grid spacings, timesteps and boundary positions. Measure rain
   coverage and intensity, storm lifetime and movement, and wind extremes in
   the same interior area. Use Earth climate analogues as reference distributions
   for Midgard's regions.
4. **Benchmark and serve forecasts.** Measure runtime, peak RAM and archive size
   for a campaign forecast on the server. Compare CPU and CUDA if the adapter
   is ready for both. The browser will open saved maps and hourly forecasts, and
   new simulations can run in a background queue.

### CUDA performance on the server

See the [server setup guide](SERVER_SETUP.md) for the CPU container, Codex CLI
over SSH and the NVIDIA driver and container checks.

ERF's AMReX backend supports CUDA, and the locked ERF source includes a native
WSM6 path with GPU kernels. Midgard's surface and heating loops and boundary
budget diagnostics still access model arrays from the CPU. Move the repeatedly
used data and operations to the device before testing a CUDA build. The
plotfile converter can run on the CPU after each save.

For the first comparison on the GTX 1660 Ti, use one MPI rank on the GPU and
the best measured rank count on the CPU. Keep the forecast grids, physics,
double precision and output cadence identical. Compare simulated hours per
wall hour, system RAM, GPU memory, pressure and mass budgets, and the wind and
rain fields. Test single precision separately if double precision limits speed.
The [ERF performance study](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024MS004884)
used A100 GPUs and much larger grids for its scaling results.

When running multiple CPU cases in parallel, check that MPI has assigned each
case a separate set of cores or let the operating system schedule the ranks.
Independent launchers can otherwise bind their ranks to the same cores.
