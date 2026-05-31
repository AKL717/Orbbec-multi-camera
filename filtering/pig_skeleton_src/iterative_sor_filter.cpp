#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

using PointT = pcl::PointXYZ;
using Cloud = pcl::PointCloud<PointT>;

static std::string stemOf(const fs::path& path) {
    return path.stem().string();
}

static std::string roundName(int iter, int meanK, double stdMul) {
    std::ostringstream oss;
    oss << "iter" << std::setw(2) << std::setfill('0') << iter
        << "_k" << meanK
        << "_std" << std::fixed << std::setprecision(2) << stdMul;
    std::string s = oss.str();
    for (char& c : s) {
        if (c == '.') c = 'p';
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: IterativeSORFilter.exe input.pcd output_dir "
                     "[mean_k=30] [std_mul=1.5] [iterations=5]\n";
        return 2;
    }

    try {
        const fs::path inputPath = argv[1];
        const fs::path outputDir = argv[2];
        const int meanK = argc >= 4 ? std::max(3, std::atoi(argv[3])) : 30;
        const double stdMul = argc >= 5 ? std::max(0.1, std::atof(argv[4])) : 1.5;
        const int iterations = argc >= 6 ? std::max(1, std::atoi(argv[5])) : 5;

        fs::create_directories(outputDir);

        Cloud::Ptr current(new Cloud);
        if (pcl::io::loadPCDFile<PointT>(inputPath.string(), *current) != 0) {
            throw std::runtime_error("failed to load input PCD via PCL: " + inputPath.string());
        }

        std::ofstream log(outputDir / "iterative_sor_summary.txt");
        if (!log) throw std::runtime_error("failed to create summary log");

        log << "input=" << inputPath << "\n";
        log << "input_points=" << current->size() << "\n";
        log << "mean_k=" << meanK << "\n";
        log << "std_mul=" << stdMul << "\n";
        log << "iterations=" << iterations << "\n\n";

        std::cout << "input_points: " << current->size() << "\n";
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

            const std::size_t before = current->size();
            const std::size_t after = filtered->size();
            const std::size_t removed = before >= after ? before - after : 0;

            const fs::path outPath = outputDir / (stemOf(inputPath) + "_" + roundName(i, meanK, stdMul) + ".pcd");
            if (pcl::io::savePCDFileASCII(outPath.string(), *filtered) != 0) {
                throw std::runtime_error("failed to save: " + outPath.string());
            }

            log << "iter=" << i
                << " before=" << before
                << " after=" << after
                << " removed=" << removed
                << " removed_ratio=" << (before > 0 ? static_cast<double>(removed) / static_cast<double>(before) : 0.0)
                << " output=" << outPath << "\n";
            std::cout << "iter " << i << ": " << before << " -> " << after
                      << " removed=" << removed << " output=" << outPath << "\n";

            current = filtered;
        }

        std::cout << "summary: " << (outputDir / "iterative_sor_summary.txt") << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
