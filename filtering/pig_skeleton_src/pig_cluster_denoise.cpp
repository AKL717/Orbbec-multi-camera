#include <pcl/filters/extract_indices.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/PointIndices.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using PointT = pcl::PointXYZ;
using Cloud = pcl::PointCloud<PointT>;

static Cloud::Ptr sorFilter(const Cloud::Ptr& input, int meanK, double stdMul, int iterations, std::ostream& log, const std::string& tag) {
    Cloud::Ptr current(new Cloud(*input));
    for (int i = 1; i <= iterations; ++i) {
        pcl::StatisticalOutlierRemoval<PointT> sor;
        sor.setInputCloud(current);
        sor.setMeanK(meanK);
        sor.setStddevMulThresh(stdMul);

        Cloud::Ptr filtered(new Cloud);
        sor.filter(*filtered);
        filtered->width = static_cast<std::uint32_t>(filtered->size());
        filtered->height = 1;
        filtered->is_dense = false;

        log << tag << "_iter=" << i
            << " before=" << current->size()
            << " after=" << filtered->size()
            << " removed=" << (current->size() > filtered->size() ? current->size() - filtered->size() : 0)
            << "\n";
        current = filtered;
    }
    return current;
}

static Cloud::Ptr largestEuclideanCluster(
    const Cloud::Ptr& input,
    double tolerance,
    int minClusterSize,
    int maxClusterSize,
    std::ostream& log) {
    pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>);
    tree->setInputCloud(input);

    std::vector<pcl::PointIndices> clusters;
    pcl::EuclideanClusterExtraction<PointT> ec;
    ec.setClusterTolerance(tolerance);
    ec.setMinClusterSize(minClusterSize);
    ec.setMaxClusterSize(maxClusterSize);
    ec.setSearchMethod(tree);
    ec.setInputCloud(input);
    ec.extract(clusters);

    std::sort(clusters.begin(), clusters.end(), [](const auto& a, const auto& b) {
        return a.indices.size() > b.indices.size();
    });

    log << "cluster_tolerance=" << tolerance << "\n";
    log << "min_cluster_size=" << minClusterSize << "\n";
    log << "clusters=" << clusters.size() << "\n";
    for (std::size_t i = 0; i < std::min<std::size_t>(clusters.size(), 20); ++i) {
        log << "cluster" << i << "_size=" << clusters[i].indices.size() << "\n";
    }

    if (clusters.empty()) {
        throw std::runtime_error("Euclidean clustering produced no cluster; increase tolerance or reduce min_cluster_size");
    }

    pcl::PointIndices::Ptr largest(new pcl::PointIndices(clusters.front()));
    pcl::ExtractIndices<PointT> extract;
    extract.setInputCloud(input);
    extract.setIndices(largest);
    extract.setNegative(false);

    Cloud::Ptr output(new Cloud);
    extract.filter(*output);
    output->width = static_cast<std::uint32_t>(output->size());
    output->height = 1;
    output->is_dense = false;
    return output;
}

static Cloud::Ptr recoverOriginalNearCore(const Cloud::Ptr& original, const Cloud::Ptr& core, double radius, std::ostream& log) {
    if (radius <= 0.0) {
        return Cloud::Ptr(new Cloud(*core));
    }

    pcl::search::KdTree<PointT> tree;
    tree.setInputCloud(core);

    Cloud::Ptr recovered(new Cloud);
    std::vector<int> indices(1);
    std::vector<float> distances(1);
    const float radius2 = static_cast<float>(radius * radius);
    for (const auto& p : *original) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        if (tree.nearestKSearch(p, 1, indices, distances) > 0 && distances[0] <= radius2) {
            recovered->push_back(p);
        }
    }
    recovered->width = static_cast<std::uint32_t>(recovered->size());
    recovered->height = 1;
    recovered->is_dense = false;

    log << "recover_radius=" << radius << "\n";
    log << "core_points=" << core->size() << "\n";
    log << "recovered_from_original=" << recovered->size() << "\n";
    return recovered;
}

static void saveAscii(const fs::path& path, const Cloud& cloud) {
    if (pcl::io::savePCDFileASCII(path.string(), cloud) != 0) {
        throw std::runtime_error("failed to save: " + path.string());
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: PigClusterDenoise.exe input.pcd output_dir "
                     "[pre_k=30] [pre_std=1.5] [pre_iter=3] "
                     "[cluster_tol=0.035] [min_cluster=1000] "
                     "[post_k=20] [post_std=2.0] [post_iter=1] [recover_radius=0]\n";
        return 2;
    }

    try {
        const fs::path inputPath = argv[1];
        const fs::path outputDir = argv[2];
        const int preK = argc >= 4 ? std::max(3, std::atoi(argv[3])) : 30;
        const double preStd = argc >= 5 ? std::max(0.1, std::atof(argv[4])) : 1.5;
        const int preIter = argc >= 6 ? std::max(0, std::atoi(argv[5])) : 3;
        const double clusterTol = argc >= 7 ? std::max(0.001, std::atof(argv[6])) : 0.035;
        const int minCluster = argc >= 8 ? std::max(1, std::atoi(argv[7])) : 1000;
        const int postK = argc >= 9 ? std::max(3, std::atoi(argv[8])) : 20;
        const double postStd = argc >= 10 ? std::max(0.1, std::atof(argv[9])) : 2.0;
        const int postIter = argc >= 11 ? std::max(0, std::atoi(argv[10])) : 1;
        const double recoverRadius = argc >= 12 ? std::max(0.0, std::atof(argv[11])) : 0.0;

        fs::create_directories(outputDir);
        std::ofstream log(outputDir / "pig_cluster_denoise_summary.txt");
        if (!log) throw std::runtime_error("failed to create summary log");

        Cloud::Ptr input(new Cloud);
        if (pcl::io::loadPCDFile<PointT>(inputPath.string(), *input) != 0) {
            throw std::runtime_error("failed to load input PCD via PCL: " + inputPath.string());
        }

        log << "input=" << inputPath << "\n";
        log << "input_points=" << input->size() << "\n";
        log << "pre_k=" << preK << " pre_std=" << preStd << " pre_iter=" << preIter << "\n";
        log << "post_k=" << postK << " post_std=" << postStd << " post_iter=" << postIter << "\n\n";

        std::cout << "input_points: " << input->size() << "\n";

        Cloud::Ptr pre = preIter > 0 ? sorFilter(input, preK, preStd, preIter, log, "pre_sor") : input;
        saveAscii(outputDir / "01_pre_sor.pcd", *pre);

        Cloud::Ptr largest = largestEuclideanCluster(pre, clusterTol, minCluster, static_cast<int>(pre->size()), log);
        saveAscii(outputDir / "02_largest_cluster.pcd", *largest);

        Cloud::Ptr recovered = recoverOriginalNearCore(input, largest, recoverRadius, log);
        saveAscii(outputDir / "02b_recovered_near_core.pcd", *recovered);

        Cloud::Ptr post = postIter > 0 ? sorFilter(recovered, postK, postStd, postIter, log, "post_sor") : recovered;
        saveAscii(outputDir / "03_largest_cluster_post_sor.pcd", *post);

        std::cout << "pre_sor_points: " << pre->size() << "\n";
        std::cout << "largest_cluster_points: " << largest->size() << "\n";
        std::cout << "recovered_points: " << recovered->size() << "\n";
        std::cout << "final_points: " << post->size() << "\n";
        std::cout << "output_dir: " << outputDir << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
