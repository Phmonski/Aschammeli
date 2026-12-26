#!/usr/bin/env python3
"""Run pinned ERF verification cases without Midgard forcing and retain evidence."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from weather.atmosphere.backend import extract, ERFBackend
from weather.atmosphere.config import Atmosphere3DConfig
from weather.atmosphere.prepare import prepare_files, erf_inputs

CASES = {
    "dry-bubble": ("Exec/RegTests/Bubble/inputs_BF02_dry_bubble", 3600),
    "moist-bubble": ("Exec/RegTests/Bubble/inputs_BF02_moist_bubble", 3600),
    "supercell": ("Exec/CanonicalTests/SuperCell_3D/inputs_supercell", 3600),
    "density-current": (
        "Exec/CanonicalTests/DensityCurrent/inputs_crse_halfdomain",
        900,
    ),
    "tracer": ("Exec/RegTests/ScalarAdvDiff/inputs_advect_uniformU", 0.2),
}

SUPERCELL_DX_M = 2000


def supercell_metrics(root, plots, extractor):
    series = []
    peak_updraft = 0.0
    finite = True
    for path in plots:
        seconds, fields = extract(path, extractor)
        finite &= all(np.isfinite(v).all() for v in fields.values())
        peak_updraft = max(peak_updraft, float(fields["z_velocity"].max()))
        series.append(
            dict(seconds=seconds, peak_updraft_m_s=float(fields["z_velocity"].max()))
        )
    first_wet_time = None
    rain = None
    for path in sorted(root.glob("rain[0-9]*")):
        seconds, surface = extract(path, extractor)
        rain = surface["precip_total_accum"][0]
        finite &= bool(np.isfinite(rain).all())
        if first_wet_time is None and np.max(rain) >= 0.1:
            first_wet_time = seconds
    if rain is None or seconds != CASES["supercell"][1] or not finite:
        return dict(completed=False)
    ny, nx = rain.shape
    spacing = SUPERCELL_DX_M / 1000
    width, length = nx * spacing, ny * spacing
    y = (np.arange(ny) + 0.5) * spacing
    x = (np.arange(nx) + 0.5) * spacing
    distance = np.minimum(
        np.minimum(y, length - y)[:, None], np.minimum(x, width - x)[None, :]
    )
    # Keep a generous margin when checking for a storm in the interior.
    interior = distance >= 20
    peak = np.unravel_index(rain.argmax(), rain.shape)
    return dict(
        peak_updraft_m_s=peak_updraft,
        first_saved_surface_rain_at_least_point_one_mm_s=first_wet_time,
        final_rain_peak_mm=float(rain[peak]),
        final_rain_peak_edge_distance_km=float(distance[peak]),
        final_rain_peak_position_km=[
            float(x[peak[1]] - width / 2),
            float(y[peak[0]] - length / 2),
        ],
        final_interior_rain_peak_mm=float(rain[interior].max()),
        final_interior_rain_fraction=(
            float(rain[interior].sum() / rain.sum()) if rain.sum() > 0 else None
        ),
        final_interior_area_at_least_point_one_mm_km2=float(
            np.sum((rain >= 0.1) & interior) * spacing**2
        ),
        dynamics=series,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=(*CASES, "hydrostatic"))
    p.add_argument("--source", type=Path, default=ROOT / "build/erf/source")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--engine-path", type=Path, default=Atmosphere3DConfig().engine())
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument(
        "--resolution",
        type=int,
        default=32,
        help="tracer cells per horizontal direction",
    )
    p.add_argument("--dt-scale", type=float, default=1)
    args = p.parse_args()
    if args.ranks < 1 or args.resolution < 8 or args.dt_scale <= 0:
        p.error("ranks, resolution and dt-scale must be positive")
    root = args.output.resolve()
    if root.exists():
        p.error("output must not already exist")
    root.mkdir(parents=True)
    c = Atmosphere3DConfig(
        ranks=args.ranks, engine_path=str(args.engine_path.resolve())
    )
    provenance = ERFBackend(c).provenance()
    overrides = [
        "erf.v=0",
        "amr.v=0",
        "erf.sum_interval=-1",
        "erf.check_int=-1",
        "erf.plot_file_1=plt",
        "erf.plot_int_1=-1",
        "max_step=1000000",
    ]
    if args.case == "hydrostatic":
        from dataclasses import replace

        c = replace(
            c,
            width_km=32,
            levels=32,
            hours=1 / 6,
            forcing=False,
            surface_interval_s=300,
            volume_interval_s=300,
        )
        terrain, profile = prepare_files(c, root)
        # Smooth periodic synthetic hill, 300 m high; an isentropic dry rest state.
        nodes = np.linspace(0, 32000, c.cells + 1)
        xx, yy = np.meshgrid(nodes, nodes)
        hill = 300 * np.sin(np.pi * xx / 32000) ** 2 * np.sin(np.pi * yy / 32000) ** 2
        with (root / "terrain.txt").open("w") as f:
            f.write(f"{c.cells+1}\n{c.cells+1}\n")
            np.savetxt(f, nodes)
            np.savetxt(f, nodes)
            np.savetxt(f, hill.T.ravel())
        profile[:, 1] = 320
        profile[:, 2:] = 0
        for name in ("sounding.txt", "inflow.txt"):
            np.savetxt(root / name, profile, header="1013.25 320 0", comments="")
        (root / "inputs").write_text(erf_inputs(c, terrain, profile))
        # Use 12 km here: a 320 K isentrope reaches microphysics' low-T limit above it.
        overrides += [
            "geometry.is_periodic=1 1 0",
            "midgard.bubble_k=0",
            "xlo.type=Periodic",
            "xhi.type=Periodic",
            "ylo.type=Periodic",
            "yhi.type=Periodic",
            "erf.pbl_type=None",
            "erf.les_type=None",
            "zlo.type=SlipWall",
            "erf.use_coriolis=false",
            "erf.rayleigh_damp_W=false",
            "erf.plot2d_per_1=-1",
            "erf.check_per=-1",
            "geometry.prob_extent=32000 32000 12000",
            "erf.terrain_z_levels="
            + " ".join(map(str, 12000 * np.linspace(0, 1, 33) ** 1.4)),
        ]
        duration = 600
    else:
        path, duration = CASES[args.case]
        shutil.copy2(args.source / path, root / "inputs")
        overrides += ["midgard.enabled=false"]
        if args.case == "tracer":
            n = args.resolution
            overrides += [
                f"amr.n_cell={n} {n} 4",
                f"erf.fixed_dt={.016/n*args.dt_scale}",
                "erf.dryscal_horiz_adv_type=WENO3",
                "erf.dryscal_vert_adv_type=WENO3",
            ]
        elif args.case == "supercell":
            overrides += [
                "amr.n_cell=75 50 48",
                f"erf.fixed_dt={4 * args.dt_scale:g}",
                f"erf.fixed_fast_dt={args.dt_scale:g}",
                "erf.check_per=900",
                "erf.plot_vars_1=density z_velocity qc qrain",
                "erf.plot2d_file_1=rain",
                "erf.plot2d_per_1=120",
                "erf.plot2d_vars_1=precip_total_accum",
            ]
        elif args.dt_scale != 1:
            dt = (1 if args.case == "density-current" else 0.5) * args.dt_scale
            overrides += [f"erf.fixed_dt={dt}", f"erf.fixed_fast_dt={dt/4}"]
    plot_period = 300 if args.case == "supercell" else duration
    overrides += [f"stop_time={duration}", f"erf.plot_per_1={plot_period}"]
    command = [str(c.engine()), "inputs", *overrides]
    if args.ranks > 1:
        command = ["mpiexec", "-n", str(args.ranks), *command]
    start = time.monotonic()
    with (root / "engine.log").open("w") as log:
        result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    summary = {
        "case": args.case,
        "command": command,
        "engine": provenance,
        "returncode": result.returncode,
        "wall_seconds": time.monotonic() - start,
    }
    plots = sorted(root.glob("plt[0-9]*"))
    if result.returncode == 0 and len(plots) >= 2:
        ex = c.engine().with_name("midgard_extract")
        t0, initial = extract(plots[0], ex)
        tf, final = extract(plots[-1], ex)
        summary["times"] = [t0, tf]
        summary["extrema"] = {
            k: [float(v.min()), float(v.max())] for k, v in final.items()
        }
        summary["finite"] = all(np.isfinite(v).all() for v in final.values())
        weight = initial.get("detJ", 1)
        m0 = np.sum(initial["density"] * weight, dtype=float)
        m1 = np.sum(final["density"] * weight, dtype=float)
        summary["relative_mass_change"] = float((m1 - m0) / m0)
        if args.case == "tracer":
            a, b = initial["rhoadv_0"], final["rhoadv_0"]
            summary["tracer_l1_return_error"] = float(abs(a - b).mean())
            summary["tracer_relative_mass_error"] = float((b.sum() - a.sum()) / a.sum())
        if args.case == "hydrostatic":
            summary["max_speed_m_s"] = max(
                float(abs(final[k]).max())
                for k in ("x_velocity", "y_velocity", "z_velocity")
            )
        summary["completed"] = abs(tf - duration) < 1e-6 and summary["finite"]
        if args.case == "supercell":
            summary.update(supercell_metrics(root, plots, ex))
    else:
        summary["completed"] = False
    (root / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
