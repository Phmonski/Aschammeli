// CPU plotfile bridge for a rectangular region on one level. Output is field-major little/native endian
// float64 in C (z,y,x) order; JSON describes it. NetCDF compression is in Python.
#include <AMReX.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_MultiFab.H>
#include <fstream>
#include <iomanip>
#include "boundary_planes.H"

int main(int argc, char** argv) {
    if (argc == 6 && std::string(argv[1]) == "--boundary-planes") {
        const std::string manifest = argv[2], output = argv[3];
        const int cells = std::stoi(argv[4]);
        const double width = std::stod(argv[5]);
        amrex::Initialize(argc, argv, false);
        if (amrex::ParallelDescriptor::NProcs() != 1) amrex::Abort("Boundary exporter uses one rank");
        midgard::write_boundary_planes(manifest, output, cells, width);
        amrex::Finalize();
        return 0;
    }
    const bool select_level = argc == 5 && std::string(argv[1]) == "--level";
    if (argc != 3 && !select_level) return 2;
    const int level = select_level ? std::stoi(argv[2]) : 0;
    const std::string input = argv[argc-2], output = argv[argc-1];
    amrex::Initialize(argc, argv, false);
    {
        if (amrex::ParallelDescriptor::NProcs() != 1) amrex::Abort("Extractor uses one rank");
        amrex::PlotFileData plot(input);
        if (!select_level && plot.finestLevel() != 0) amrex::Abort("Select a level for a multilevel plotfile");
        if (level < 0 || level > plot.finestLevel()) amrex::Abort("Requested plot level is unavailable");
        const auto& level_boxes = plot.boxArray(level);
        const auto box = level_boxes.minimalBox();
        if (level_boxes.numPts() != box.numPts()) amrex::Abort("Requested plot level does not fill a rectangle");
        amrex::BoxArray boxes(box);
        amrex::DistributionMapping dm(boxes);
        amrex::MultiFab dest(boxes, dm, 1, 0);
        std::ofstream raw(output + ".bin", std::ios::binary);
        std::ofstream meta(output + ".json");
        meta << std::setprecision(17) << "{\"time\":" << plot.time()
             << ",\"index_origin\":[" << box.smallEnd(0) << ',' << box.smallEnd(1) << ',' << box.smallEnd(2) << ']'
             << ",\"shape\":[" << box.length(2) << ',' << box.length(1) << ',' << box.length(0)
             << "],\"fields\":[";
        bool first = true;
        for (const auto& name : plot.varNames()) {
            if (!first) meta << ',';
            first = false;
            meta << '"' << name << '"';
            auto data = plot.get(level, name);
            dest.ParallelCopy(data, 0, 0, 1);
            for (amrex::MFIter mfi(dest); mfi.isValid(); ++mfi) {
                const auto a = dest.const_array(mfi);
                for (int k=box.smallEnd(2); k<=box.bigEnd(2); ++k)
                    for (int j=box.smallEnd(1); j<=box.bigEnd(1); ++j)
                        for (int i=box.smallEnd(0); i<=box.bigEnd(0); ++i) {
                            double value = a(i,j,k);
                            raw.write(reinterpret_cast<const char*>(&value), sizeof(value));
                        }
            }
        }
        meta << "]}\n";
        if (!raw || !meta) amrex::Abort("Failed writing extracted fields");
    }
    amrex::Finalize();
}
