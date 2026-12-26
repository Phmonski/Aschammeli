# Local 3D prototype validation — 24 September 2026

**The prototype runs, but the complete scientific acceptance gate is not passed.**
Storm development, surface precipitation, a dry control, archive compatibility,
restart and cancellation are demonstrated. Rainfall is strongly sensitive to
horizontal resolution and timestep. Water and energy budget closure still need
work. Keep this backend experimental; do not replace the existing world solver
on the strength of these results.

## Application and engine checks

The original 104 tests remain in the suite and pass. The final full run passed 117
tests with native integration enabled; the subsequently added land/water test
also passed (118 checks in total). Fourteen atmosphere tests cover
configuration, SI inputs, geography/rim checks, initial-only D20 behavior,
cooling-only portal forcing, incomplete native writes, NetCDF round trips,
version dispatch, altitude interpolation, profiles, invalid fields, precipitation
intervals, viewer labels, native restart and cancellation. Native tests require
`MIDGARD_TEST_ERF=1`; the default suite skips that one test when ERF is unavailable.

The native lifecycle test compares a run restarted at 60 seconds against an
uninterrupted run at 120 seconds, then cancels another run and checks that
completed output survives. Restart retains native state and the exact engine
build. Build hooks were applied twice to both an existing tree and fresh copies
of the pinned upstream files; the second application made no changes.

The pinned ERF verification cases completed with Midgard forcing disabled:

| Case | Simulated duration | Result |
| --- | ---: | --- |
| Dry rising bubble | 3,600 s | Finite fields; relative dry-mass change 1.19 × 10⁻¹⁶; final vertical velocity −15.57 to +13.00 m/s |
| Moist rising bubble (upstream Kessler case) | 3,600 s | Finite fields and condensate; relative dry-mass change 2.47 × 10⁻¹⁶ |
| Density current | 900 s | Finite spreading cold anomaly; final potential temperature 290.48–300.10 K |
| Hydrostatic rest over a smooth 300 m hill | 600 s | Maximum speed 1.04 × 10⁻¹¹ m/s; relative mass change −1.64 × 10⁻¹⁶ |
| Periodic tracer, 32² horizontal cells | 0.2 s, two x/one y traversals | Relative tracer-mass error 1.19 × 10⁻¹⁶; L1 return error 0.00936 |
| Periodic tracer, 64² horizontal cells | Same physical duration | Relative tracer-mass error 2.38 × 10⁻¹⁶; L1 return error 0.00541 |

The density-current case has an open boundary, so its −3.74 × 10⁻⁴ relative mass
change is **not** a conservation error. The tracer begins with a localized
profile; these two measurements do not establish a formal convergence order.
The bubble runs follow the pinned input files, extended through their specified
3,600-second stop time. Numerical comparison with published reference fields
remains pending. Their completion alone does not certify the Midgard adapter.

The rest-state check found and fixed a periodic-boundary bug in the adapter.
Restart testing found and fixed replacement of saved hydrostatic ghost values.
Longer runs found pressure drift with unconstrained extrapolated lateral
pressure; the current adapter supplies hydrostatic external sounding pressure.
No temperature floor was added to hide the failure.

## Six-hour weather demonstration

Both runs use a 64 × 64 km domain, 2 km horizontal cells, 48 stretched layers,
a 24 km model top, summer conditions and map centre (0, 0). They use one CPU rank.
The forcing, initial thermal profile and perturbation seed match; moisture and
wind profiles differ. These are experimental idealized soundings.

| Measurement | Storm | Fair control |
| --- | ---: | ---: |
| Completed simulated duration | 6 h | 6 h |
| Peak saved updraft | 14.34 m/s | 2.29 m/s |
| Peak cloud-water mixing ratio | 2.14 g/kg dry air | 0 |
| Peak rain mixing ratio | 3.62 g/kg dry air | 0 |
| Maximum accumulated surface fallout | 50.65 mm | 0 mm |
| Wall time, including archive conversion | 1,162 s | 931 s |
| Sampled engine-process RSS | 184 MiB | 178 MiB |
| Disk usage | 504 MiB | 536 MiB |

Wall times were measured while other verification work ran on this machine;
they are not isolated throughput measurements. Disk totals include native
plotfiles and checkpoints; the fair run also includes the newly added immutable
engine copy. Earlier development archives without an engine copy cannot be
restarted using a different build. All saved water mixing ratios were nonnegative. Surface fallout is
liquid-water equivalent, including frozen precipitation. The largest rainfall
amounts are concentrated near a lateral boundary in this demonstration. That
pattern requires boundary-sensitivity testing; it is not evidence of a validated
interior storm solution.

Local artifacts, retained under ignored `runs/`:

- `runs/archive/3d-experiments/3d-pressure-storm/` and `runs/archive/3d-experiments/3d-pressure-fair64/`: six-hour archives.
- `runs/archive/3d-experiments/3d-validation/storm-control.png`: cross-sections, precipitation and evolution.
- `runs/archive/3d-experiments/3d-verification/*/verification.json`: commands, provenance, logs and measurements.
- `runs/archive/logs/3d-final-tests.log`: final application test output.

Reproduce the weather cases with the commands in [the usage guide](ATMOSPHERE_3D.md),
changing only `--sounding` and the output directory for the control. Build hashes
in each archive identify the exact adapter revision used during development.

## Timestep, refinement and budget assessment

One-hour storm tests, with the same 64 km domain and 48 vertical layers:

| Configuration | Peak saved updraft | Maximum fallout after 1 h |
| --- | ---: | ---: |
| 2 km, adaptive default CFL | 13.21 m/s | 5.24 mm |
| 2 km, dynamical timestep capped at 5 s | 10.16 m/s | 0.58 mm |
| 1 km, adaptive default CFL | 22.97 m/s | 57.58 mm |

**Rainfall has not converged.** These results require further timestep,
vertical/horizontal refinement and boundary-treatment studies before quantitative
weather claims. The five-second cap is enforced by the adapter: the pinned
ERF `dt_max` setting only limits its anelastic path, not the compressible path
used here. An earlier run changing that setting alone was excluded from this table.

The final continuity diagnostic integrates ERF's actual acoustic-substep averaged
boundary mass flux independently of domain mass change. In the one-hour capped
run its relative closure residual is −9.15 × 10⁻¹¹, consistent with rounding of
archived float32 atmospheric fields. It includes terrain face metrics and avoids
the large errors produced by estimating mass flux from sparse cell-centred output.

Water and moist-energy diagnostics use per-step reconstructed face fluxes,
recorded thermal sources, surface sensible/moisture fluxes and fallout. For the
same run their residuals relative to initial contents are approximately **−3.57%**
and **−5.83%**. These are **incomplete budget residuals**, not established solver
conservation errors: scalar reconstruction differs from native transport, and
energy omits sponge work, surface stress work and unresolved diffusion fluxes.
The full water/energy acceptance gate remains open. Sparse-volume-only budget
reports from earlier development runs should not be used as numerical error estimates.

## Remaining delivery gates

- Quantitative comparison against published bubble/density-current reference solutions.
- Complete native water and energy source/flux accounting, including diffusion,
  microphysics, boundary work and sponge terms.
- Rainfall/timestep/refinement convergence and pressure-outlet sensitivity.
- Broader terrain, coastline, seasonal and portal-domain experiments. Unit checks
  cover map registration, solar forcing reuse, land/water thermal response,
  cooling-only portal behavior and initial-only D20; they do not replace those runs.
- Interactive desktop testing on a display. Headless rendering and query tests pass.
- Full-size six-hour, 24-hour and week-long stability/performance studies.

The final default-domain benchmark is recorded in
`runs/archive/3d-experiments/3d-validation/default-benchmark/metadata.json`: **120 × 120 × 64 cells**,
four MPI ranks and ten simulated minutes completed in **318.14 s** including
conversion, with **1.86 GiB sampled engine RSS** and **737 MiB disk usage**.
Memory is a sampled engine-process-tree measurement, not a measurement of every
Python/converter allocation. This short run does not establish six-hour,
24-hour, week-long or overnight throughput; no such extrapolation is accepted.
