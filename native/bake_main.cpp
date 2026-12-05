#include "atlas.hpp"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: head-bake mesh.npz prepared-case calibrated-depth web-dir output-dir "
                     "[measured-jaw.npz]\n";
        return 2;
    }
    try {
        cv::setNumThreads(8);
        const auto captures =
            face::load_captures(argv[2], argv[3], argc == 7 ? face::fs::path(argv[6]) : face::fs::path());
        auto baked = face::bake(face::load_mesh(argv[1]), captures);
        face::deliver(baked, captures, argv[2], argv[4], argv[5]);
        std::cout << baked.report.dump(2) << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
