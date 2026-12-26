#!/usr/bin/env python3
"""Build the locked CPU/MPI engine and plotfile bridge; no system installs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "native/erf"


def call(*args, cwd=None):
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def replace_once(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f"Pinned ERF hook changed: {path}")
    path.write_text(text.replace(old, new))


def install_adapter(source):
    dest = source / "Source/Midgard"
    dest.mkdir(exist_ok=True)
    for name in (
        "Midgard.H",
        "initial_perturbation.H",
        "extract.cpp",
        "budgets.H",
        "boundary_planes.H",
    ):
        if (
            not (dest / name).exists()
            or (dest / name).read_bytes() != (ADAPTER / name).read_bytes()
        ):
            # Give changed headers a fresh timestamp so CMake rebuilds users
            # even when the adapter was edited before the last compilation.
            shutil.copy(ADAPTER / name, dest / name)
    path = source / "Source/SourceTerms/ERF_MakeSources.cpp"
    replace_once(
        path,
        "using namespace amrex;",
        '#include "../Midgard/Midgard.H"\n\nusing namespace amrex;',
    )
    marker = "        const Array4<const Real>& z_cc_arr = z_phys_cc->const_array(mfi);"
    previous_source_hook = (
        "if (is_slow_step) midgard::sources(bx, cell_data, z_cc_arr, cell_src, time_d);"
    )
    source_hook = previous_source_hook.replace("time_d);", "time_d, level);")
    if previous_source_hook in path.read_text():
        replace_once(path, previous_source_hook, source_hook)
    replace_once(path, marker, marker + "\n        " + source_hook)
    replace_once(
        source / "Exec/ERF_Prob.cpp",
        '#include "Prob/ERF_InitCustomPert_UserDefined.H"',
        '#include "Midgard/initial_perturbation.H"',
    )
    bc = source / "Source/BoundaryConditions/ERF_PhysBCFunct.cpp"
    replace_once(
        bc,
        "using namespace amrex;",
        '#include "../Midgard/Midgard.H"\n\nusing namespace amrex;',
    )
    previous_cons_hook = "midgard::boundary(cbx1,domain,cons_arr,velx_arr,vely_arr,z_nd_arr,-1,icomp,ncomp);"
    timed_cons_hook = previous_cons_hook.replace("ncomp);", "ncomp,time);")
    if previous_cons_hook in bc.read_text():
        replace_once(bc, previous_cons_hook, timed_cons_hook)
    for old, new in (
        (
            "impose_lateral_cons_bcs(cons_arr,velx_arr,vely_arr,cbx1,domain,icomp,ncomp,nghost,time);",
            timed_cons_hook,
        ),
        (
            "impose_lateral_xvel_bcs(dest_arr,velx_arr,vely_arr,xbx1,domain,bccomp,time);",
            "midgard::boundary(xbx1,domain,dest_arr,velx_arr,vely_arr,z_nd_arr,0);",
        ),
        (
            "impose_lateral_yvel_bcs(dest_arr,velx_arr,vely_arr,ybx1,domain,bccomp,time);",
            "midgard::boundary(ybx1,domain,dest_arr,velx_arr,vely_arr,z_nd_arr,1);",
        ),
    ):
        guarded = "if (!m_geom.isPeriodic(0) && !m_geom.isPeriodic(1)) " + new
        legacy = old + "\n                    " + new
        if legacy in bc.read_text():
            bc.write_text(
                bc.read_text().replace(legacy, old + "\n                    " + guarded)
            )
        replace_once(bc, old, old + "\n                    " + guarded)
    # ERF's periodic writers otherwise save the first step *after* a deadline.
    # Cap, never enlarge, the CFL-selected dt so forecasts and restarts share
    # exact output boundaries. Acoustic substeps remain controlled by ERF.
    if (
        'amrex::ParmParse midgard_pp("midgard");'
        not in (source / "Source/TimeIntegration/ERF_ComputeTimestep.cpp").read_text()
    ):
        replace_once(
            source / "Source/TimeIntegration/ERF_ComputeTimestep.cpp",
            "    dt[0] = dt_0;",
            """    amrex::ParmParse midgard_pp("midgard");
        double output_interval = 0;
        midgard_pp.query("output_interval", output_interval);
        if (output_interval > 0) {
            double next_output = (std::floor((cur_time_d + 1.e-7) / output_interval) + 1) * output_interval;
            dt_0 = std::min(dt_0, next_output - cur_time_d);
        }
        dt[0] = dt_0;""",
        )
    replace_once(
        source / "Source/TimeIntegration/ERF_ComputeTimestep.cpp",
        '    midgard_pp.query("output_interval", output_interval);',
        """    midgard_pp.query("output_interval", output_interval);
    double midgard_max_dt = 0;
    midgard_pp.query("max_timestep_s", midgard_max_dt);
    if (midgard_max_dt > 0) dt_0 = std::min(dt_0, midgard_max_dt);""",
    )
    # Current checkpoints contain complete hydrostatic base-state ghost cells.
    # Re-extrapolating them changes terrain boundary pressure on restart.
    replace_once(
        source / "Source/ERF.cpp",
        "            (*physbcs_base[lev])(base_state[lev],0,base_state[lev].nComp(),base_state[lev].nGrowVect());",
        """            amrex::ParmParse midgard_restart_pp("midgard");
            bool preserve_sounding_base = false;
            midgard_restart_pp.query("enabled", preserve_sounding_base);
            if (!preserve_sounding_base)
                (*physbcs_base[lev])(base_state[lev],0,base_state[lev].nComp(),base_state[lev].nGrowVect());""",
    )
    replace_once(
        source / "Source/ERF.cpp",
        "        write_now = (cur_time > (next_file_time - 0.1*dt_0));",
        """        amrex::ParmParse output_pp("midgard");
        double exact_period = 0;
        output_pp.query("output_interval", exact_period);
        const double tolerance = exact_period > 0 ? 1.e-7 : 0.1*dt_0;
        write_now = (cur_time >= next_file_time - tolerance);""",
    )
    arrays = source / "Source/ERF_MakeNewArrays.cpp"
    replace_once(
        arrays,
        "using namespace amrex;",
        '#include "Midgard/Midgard.H"\nusing namespace amrex;',
    )
    marker = "    lmask_lev[lev][0]->setVal(solverChoice.is_land[lev]);"
    previous_mask_hook = "midgard::land_mask(*lmask_lev[lev][0]);"
    mask_hook = "midgard::land_mask(*lmask_lev[lev][0], lev, geom[lev].Domain());"
    if previous_mask_hook in arrays.read_text():
        replace_once(arrays, previous_mask_hook, mask_hook)
    replace_once(arrays, marker, marker + "\n    " + mask_hook)
    evolution = source / "Source/ERF.cpp"
    # Startup AMR tagging fills the coarse ghost cells before InitData_post.
    # Make the first replay planes available there, once init_bcs has run.
    new_level = source / "Source/ERF_MakeNewLevel.cpp"
    marker = """    if (lev == 0) init_bcs();

    if ( solverChoice.terrain_type == TerrainType::EB ||"""
    replace_once(
        new_level,
        marker,
        """    if (lev == 0) {
        init_bcs();
        if (input_bndry_planes && max_level > 0 && restart_chkfile.empty()) {
            m_r2d->read_time_file();
            m_r2d->read_input_files(time + start_time, 0.0, m_bc_extdir_vals);
        }
    }

    if ( solverChoice.terrain_type == TerrainType::EB ||""",
    )
    replace_once(
        evolution,
        """    if (input_bndry_planes) {
        // Read the "time.dat" file to know what data is available""",
        """    if (input_bndry_planes && (max_level == 0 || !restart_chkfile.empty())) {
        // Read the "time.dat" file to know what data is available""",
    )
    # Boundary registers contain level-zero indices. Applying them to a fine
    # box can overwrite its valid interior with external boundary values.
    bc_directory = source / "Source/BoundaryConditions"
    replace_once(
        bc_directory / "ERF_FillPatch.cpp",
        "    if (m_r2d && !solverChoice.use_real_bcs) fill_from_bndryregs(mfs_vel,time);",
        "    // Fine-grid ghost cells already came from FillPatchTwoLevels.",
    )
    replace_once(
        bc_directory / "ERF_FillIntermediatePatch.cpp",
        "    if (m_r2d && !solverChoice.use_real_bcs) { fill_from_bndryregs(mfs_vel,time); }",
        "    if (lev == 0 && m_r2d && !solverChoice.use_real_bcs) { fill_from_bndryregs(mfs_vel,time); }",
    )
    replace_once(
        evolution,
        "using namespace amrex;",
        '#include "Midgard/budgets.H"\nusing namespace amrex;',
    )
    previous_budget_call = """midgard::boundary_budget(cur_time, vars_new[0][Vars::cons],
            vars_new[0][Vars::xvel], vars_new[0][Vars::yvel], vars_new[0][Vars::zvel],
            *z_phys_cc[0], *ax[0], *ay[0], geom[0]);"""
    budget_call = previous_budget_call.replace(
        "geom[0]);", "geom[0], solverChoice.moisture_indices);"
    )
    patched = evolution.read_text()
    if previous_budget_call in patched:
        evolution.write_text(patched.replace(previous_budget_call, budget_call))
    marker = "    double cur_time = static_cast<double>(t_new[0]);"
    replace_once(evolution, marker, marker + "\n    " + budget_call)
    marker = "        ComputeDt(step, cur_time);"
    replace_once(
        evolution,
        marker,
        "        midgard::update_outlet_mass_feedback(cur_time, vars_new[0][Vars::cons], *detJ_cc[0], geom[0]);\n"
        + marker,
    )
    marker = "        t_new[0] = cur_time;"
    if budget_call not in evolution.read_text()[evolution.read_text().index(marker) :]:
        replace_once(evolution, marker, marker + "\n        " + budget_call)
    marker = "        t_new[0] = cur_time;"
    replace_once(
        evolution,
        marker,
        marker
        + "\n        midgard::mass_export(cur_time, dt[0], avg_xmom[0], avg_ymom[0], geom[0]);",
    )
    cmake = source / "Exec/CMakeLists.txt"
    text = cmake.read_text()
    if "add_executable(midgard_extract" not in text:
        cmake.write_text(
            text
            + "\nadd_executable(midgard_extract ${PROJECT_SOURCE_DIR}/Source/Midgard/extract.cpp)\ntarget_link_libraries(midgard_extract PRIVATE AMReX::amrex)\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "build/erf/source")
    parser.add_argument(
        "--build-directory", type=Path, default=ROOT / "build/erf/cmake"
    )
    parser.add_argument("--prefix", type=Path, default=ROOT / "build/erf")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--configure-only", action="store_true")
    args = parser.parse_args()
    lock = json.loads((ADAPTER / "lock.json").read_text())
    if not args.source.exists():
        call(
            "git",
            "clone",
            "--no-checkout",
            "--filter=blob:none",
            lock["repository"],
            args.source,
        )
        call("git", "checkout", lock["commit"], cwd=args.source)
        call(
            "git",
            "submodule",
            "update",
            "--init",
            "--depth",
            "1",
            "Submodules/AMReX",
            cwd=args.source,
        )
    for path, expected in (
        (args.source, lock["commit"]),
        (args.source / "Submodules/AMReX", lock["amrex_commit"]),
    ):
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip()
        if actual != expected:
            raise RuntimeError(f"Expected {expected} in {path}, found {actual}")
    adapter_digest = hashlib.sha256(
        Path(__file__).read_bytes()
        + b"".join(p.read_bytes() for p in sorted(ADAPTER.glob("*")) if p.is_file())
    ).hexdigest()
    install_adapter(args.source)
    call(
        "cmake",
        "-S",
        args.source,
        "-B",
        args.build_directory,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DERF_ENABLE_MPI=ON",
        "-DERF_ENABLE_OPENMP=OFF",
        "-DERF_ENABLE_NETCDF=OFF",
        "-DERF_ENABLE_TESTS=OFF",
        "-DERF_PRECISION=DOUBLE",
    )
    if args.configure_only:
        return
    call(
        "cmake",
        "--build",
        args.build_directory,
        "--target",
        "erf_exec",
        "midgard_extract",
        "-j",
        args.jobs,
    )
    bin_dir = args.prefix / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    provenance = dict(lock, adapter_sha256=adapter_digest)
    for name in ("erf_exec", "midgard_extract"):
        temporary = bin_dir / (name + ".new")
        shutil.copy2(args.build_directory / "Exec" / name, temporary)
        temporary.replace(bin_dir / name)
        provenance[name + "_sha256"] = hashlib.sha256(
            (bin_dir / name).read_bytes()
        ).hexdigest()
    (bin_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Built {bin_dir / 'erf_exec'}")


if __name__ == "__main__":
    main()
