#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using CloudPtr = Cloud::Ptr;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: edge_flap_removal.exe input.pcd output_dir [k=40] [asym_thresh=0.35] [boundary_margin=0.02]\n"
                     "  k: number of nearest neighbors for local analysis\n"
                     "  asym_thresh: asymmetry threshold (0-1), lower = more aggressive removal\n"
                     "  boundary_margin: extra margin when trimming boundary points (meters)\n";
        return 2;
    }

    const fs::path inputPath = argv[1];
    const fs::path outputDir = argv[2];
    const int k = argc >= 4 ? std::atoi(argv[3]) : 40;
    const double asymThresh = argc >= 5 ? std::atof(argv[4]) : 0.35;
    const double boundaryMargin = argc >= 6 ? std::atof(argv[5]) : 0.02;

    fs::create_directories(outputDir);

    CloudPtr cloud(new Cloud);
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(inputPath.string(), *cloud) != 0) {
        std::cerr << "Failed to load: " << inputPath << "\n";
        return 1;
    }

    pcl::search::KdTree<pcl::PointXYZ> tree;
    tree.setInputCloud(cloud);

    std::vector<int> indices(k);
    std::vector<float> distances(k);

    std::vector<float> asymmetry(cloud->size(), 0.0f);
    float maxAsym = 0.0f;

    for (std::size_t i = 0; i < cloud->size(); ++i) {
        const auto& p = cloud->points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            asymmetry[i] = -1.0f;
            continue;
        }

        int found = tree.nearestKSearch(i, k, indices, distances);
        if (found < k/2) { asymmetry[i] = -1.0f; continue; }

        // Compute centroid of neighbors relative to query point
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (int j = 0; j < found; ++j) {
            const auto& np = cloud->points[indices[j]];
            cx += static_cast<double>(np.x) - p.x;
            cy += static_cast<double>(np.y) - p.y;
            cz += static_cast<double>(np.z) - p.z;
        }
        cx /= found; cy /= found; cz /= found;

        // For a symmetric neighborhood, centroid should be near zero
        // For an edge/flap, centroid is offset to one side
        double centroidDist = std::sqrt(cx*cx + cy*cy + cz*cz);

        // Normalize by average neighbor distance
        double avgDist = 0.0;
        for (int j = 0; j < found; ++j) avgDist += std::sqrt(static_cast<double>(distances[j]));
        avgDist /= found;
        if (avgDist < 1e-9) { asymmetry[i] = -1.0f; continue; }

        asymmetry[i] = static_cast<float>(centroidDist / avgDist);
        maxAsym = std::max(maxAsym, asymmetry[i]);
    }

    // Separate: keep surface points (low asymmetry), remove flap points (high asymmetry)
    CloudPtr clean(new Cloud);
    CloudPtr removed(new Cloud);
    for (std::size_t i = 0; i < cloud->size(); ++i) {
        if (asymmetry[i] < 0.0f || asymmetry[i] <= asymThresh) {
            clean->push_back(cloud->points[i]);
        } else {
            removed->push_back(cloud->points[i]);
        }
    }

    clean->width = clean->size(); clean->height = 1; clean->is_dense = false;
    removed->width = removed->size(); removed->height = 1; removed->is_dense = false;

    fs::path outClean = outputDir / (inputPath.stem().string() + "_noflap.pcd");
    fs::path outRemoved = outputDir / (inputPath.stem().string() + "_flaps_removed.pcd");
    pcl::io::savePCDFileASCII(outClean.string(), *clean);
    pcl::io::savePCDFileASCII(outRemoved.string(), *removed);

    std::ofstream log(outputDir / "edge_flap_summary.txt");
    log << std::fixed << std::setprecision(6);
    log << "input: " << inputPath << " points=" << cloud->size() << "\n";
    log << "k: " << k << " asym_thresh: " << asymThresh << "\n";
    log << "max_asymmetry: " << maxAsym << "\n";
    log << "kept: " << clean->size() << " (" << (100.0*clean->size()/cloud->size()) << "%)\n";
    log << "removed: " << removed->size() << " (" << (100.0*removed->size()/cloud->size()) << "%)\n";
    log << "output_clean: " << outClean << "\n";
    log << "output_removed: " << outRemoved << "\n";

    std::cout << "input: " << cloud->size() << " points\n";
    std::cout << "max_asymmetry: " << maxAsym << "\n";
    std::cout << "kept: " << clean->size() << " removed: " << removed->size() << "\n";
    std::cout << "clean: " << outClean << "\n";
    std::cout << "removed: " << outRemoved << "\n";
    return 0;
}
