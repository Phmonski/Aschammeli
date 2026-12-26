// Resample single-level parent plotfiles to ERF's native lateral-plane format.
#include <AMReX_BndryRegister.H>
#include <AMReX_PlotFileUtil.H>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

namespace midgard {
inline void write_boundary_planes(const std::string& manifest, const std::string& output,
                                  int cells, double child_width_m) {
    if (cells <= 0 || !std::isfinite(child_width_m) || child_width_m <= 0) {
        amrex::Abort("Invalid child grid");
    }
    if (!std::filesystem::create_directory(output)) {
        amrex::Abort("Boundary output directory already exists");
    }
    std::ifstream paths(manifest);
    std::ofstream times(output + "/time.dat");
    if (!paths || !times) amrex::Abort("Cannot open boundary-plane manifest or time file");
    times << std::setprecision(17);
    const double child_dx = child_width_m / cells;
    const std::array<std::pair<std::string, std::vector<std::string>>, 5> variables{{
        {"density", {"density"}}, {"theta", {"theta"}},
        {"velocity", {"x_velocity", "y_velocity", "z_velocity"}},
        {"qv", {"qv"}}, {"qc", {"qc"}},
    }};

    int step = 0;
    double previous_time = -std::numeric_limits<double>::infinity();
    std::string path;
    while (std::getline(paths, path)) {
        amrex::PlotFileData plot(path);
        if (plot.finestLevel() != 0 || !std::isfinite(plot.time()) || plot.time() <= previous_time) {
            amrex::Abort("Parent plotfiles must be single-level and ordered by increasing time");
        }
        const auto bounds = plot.probDomain(0);
        const auto lo = plot.probLo();
        const auto hi = plot.probHi();
        const auto dx = plot.cellSize(0);
        const double x0 = (lo[0] + hi[0] - child_width_m) / 2;
        const double y0 = (lo[1] + hi[1] - child_width_m) / 2;
        const auto child = amrex::Box(amrex::IntVect(0, 0, 0),
                                      amrex::IntVect(cells - 1, cells - 1, bounds.length(2) - 1));
        const amrex::BoxArray parent_boxes(bounds), child_boxes(child);
        const amrex::DistributionMapping parent_mapping(parent_boxes), child_mapping(child_boxes);
        const auto snapshot = amrex::Concatenate(output + "/bndry_output", step);
        const auto level = snapshot + "/Level_0";
        std::filesystem::create_directories(level);

        for (const auto& [variable, components] : variables) {
            const int count = static_cast<int>(components.size());
            amrex::MultiFab field(parent_boxes, parent_mapping, count, 0);
            for (int component = 0; component < count; ++component) {
                auto input = plot.get(0, components[component]);
                field.ParallelCopy(input, 0, component, 1);
            }
            const auto data = field.const_array(0);
            amrex::BndryRegister planes(child_boxes, child_mapping, 1, 1, 0, count);
            for (amrex::OrientationIter it; it != nullptr; ++it) {
                const auto face = it();
                if (face.coordDir() >= 2) continue;
                auto& plane = planes[face];
                for (amrex::FabSetIter tile(plane); tile.isValid(); ++tile) {
                    const auto box = tile.validbox();
                    const auto dest = plane.array(tile);
                    for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
                        for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
                            const double x = (x0 + (i + .5) * child_dx - lo[0]) / dx[0] - .5;
                            const double y = (y0 + (j + .5) * child_dx - lo[1]) / dx[1] - .5;
                            const int p = static_cast<int>(std::floor(x));
                            const int q = static_cast<int>(std::floor(y));
                            if (p < 0 || p + 1 >= bounds.length(0) ||
                                q < 0 || q + 1 >= bounds.length(1)) {
                                amrex::Abort("The parent grid must enclose the child boundary and its ghost cells");
                            }
                            const double wx = x - p, wy = y - q;
                            const int px = bounds.smallEnd(0) + p, py = bounds.smallEnd(1) + q;
                            for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
                                const int pz = bounds.smallEnd(2) + k;
                                for (int c = 0; c < count; ++c) {
                                    const double value =
                                        (1 - wy) * ((1 - wx) * data(px, py, pz, c) + wx * data(px + 1, py, pz, c)) +
                                        wy * ((1 - wx) * data(px, py + 1, pz, c) + wx * data(px + 1, py + 1, pz, c));
                                    if (!std::isfinite(value)) amrex::Abort("Nonfinite parent boundary field");
                                    dest(i, j, k, c) = value;
                                }
                            }
                        }
                    }
                }
                plane.write(amrex::Concatenate(level + "/" + variable + '_', face, 1));
            }
        }
        times << step++ << ' ' << plot.time() << '\n';
        previous_time = plot.time();
    }
    if (step < 3 || !times) amrex::Abort("Boundary replay requires at least three snapshots");
}
}
