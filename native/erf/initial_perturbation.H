// Optional isentropic, planar pressure pulse for dry boundary verification.
amrex::ParmParse midgard_pp("midgard");
amrex::Real pulse_fraction = 0, pulse_x = 0, pulse_radius = 6000;
midgard_pp.query("pressure_pulse_fraction", pulse_fraction);
midgard_pp.query("pressure_pulse_x", pulse_x);
midgard_pp.query("pressure_pulse_radius", pulse_radius);
const auto dx=geomdata.CellSize();
const auto lo=geomdata.ProbLo();
if (pulse_fraction != 0) {
    AMREX_ALWAYS_ASSERT(pulse_fraction > -1 && pulse_radius > 0);
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        const auto relative_x = (lo[0] + (i + .5) * dx[0] - pulse_x) / pulse_radius;
        if (std::abs(relative_x) >= 1) return;
        const auto envelope = std::cos(1.5707963267948966 * relative_x);
        const auto perturbation = std::pow(1 + pulse_fraction * envelope * envelope, iGamma) - 1;
        // Scale density and rho-theta together to preserve potential temperature.
        state_pert(i, j, k, Rho_comp) = perturbation * state(i, j, k, Rho_comp);
        state_pert(i, j, k, RhoTheta_comp) = perturbation * state(i, j, k, RhoTheta_comp);
    });
} else {
    // Apply the finite warm perturbation at initialization.
    amrex::Real amplitude = 0, cx = 0, cy = 0, vertical_radius = 1800;
    midgard_pp.query("bubble_k", amplitude);
    midgard_pp.query("bubble_x", cx);
    midgard_pp.query("bubble_y", cy);
    midgard_pp.query("bubble_vertical_radius_m", vertical_radius);
    AMREX_ALWAYS_ASSERT(std::isfinite(vertical_radius) && vertical_radius > 0);
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        double x = lo[0] + (i + .5) * dx[0], y = lo[1] + (j + .5) * dx[1];
        double h = z_cc(i, j, k);
        double r2 = std::pow((x - cx) / 10000, 2) + std::pow((y - cy) / 10000, 2)
                  + std::pow((h - 2000) / vertical_radius, 2);
        double dtheta = r2 < 1 ? amplitude * std::pow(std::cos(1.5707963267948966 * std::sqrt(r2)), 2) : 0;
        double rho = state(i, j, k, Rho_comp), theta = state(i, j, k, RhoTheta_comp) / rho;
        // Keep rho*theta (and therefore pressure at fixed mixing ratio) unchanged.
        double density = rho * theta / (theta + dtheta);
        state_pert(i, j, k, Rho_comp) = density - rho;
        state_pert(i, j, k, RhoTheta_comp) = 0;
        state_pert(i, j, k, RhoQ1_comp) = (density - rho) * state(i, j, k, RhoQ1_comp) / rho;
    });
}
