#include "atlas.hpp"
#include "radial.hpp"
#include "refinement.hpp"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 5) {
        std::cerr << "Usage: head-fuse prepared-case depth-dir web-dir output-dir\n";
        return 2;
    }
    try {
        cv::setNumThreads(8);
        auto captures = face::load_captures(argv[1], argv[2]);
        const auto registration = face::register_anatomy(captures);
        auto surface = face::fuse_depth(captures);
        const auto refinement = face::refine_surface(surface.mesh, captures);
        const auto projectors = face::bind_photos(surface.mesh, captures);
        for (int i = 0; i < 3; ++i)
            captures[i].mask |= surface.measured_jaw[i];
        std::cout << surface.report.dump(2) << std::endl;
        auto atlas = face::bake(std::move(surface.mesh), captures);
        atlas.report["radial_fusion"] = surface.report;
        atlas.report["anatomical_registration"] = registration;
        atlas.report["photometric_surface_fit"] = refinement;
        atlas.report["photo_binding"] = projectors;
        face::deliver(atlas, captures, argv[1], argv[3], argv[4]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
