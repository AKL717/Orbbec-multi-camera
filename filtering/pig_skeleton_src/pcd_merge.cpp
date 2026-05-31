#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: pcd_merge.exe output.pcd input1.pcd input2.pcd [input3.pcd ...]\n";
        return 2;
    }

    try {
        const fs::path output = argv[1];
        pcl::PointCloud<pcl::PointXYZ> merged;
        for (int i = 2; i < argc; ++i) {
            const fs::path input = argv[i];
            pcl::PointCloud<pcl::PointXYZ> cloud;
            if (pcl::io::loadPCDFile<pcl::PointXYZ>(input.string(), cloud) != 0) {
                throw std::runtime_error("failed to read PCD: " + input.string());
            }
            const std::size_t before = merged.size();
            merged += cloud;
            std::cout << "input: " << input << " points=" << cloud.size()
                      << " merged=" << merged.size() << " added=" << (merged.size() - before) << "\n";
        }
        merged.width = static_cast<std::uint32_t>(merged.size());
        merged.height = 1;
        merged.is_dense = false;
        fs::create_directories(output.parent_path());
        if (pcl::io::savePCDFileASCII(output.string(), merged) != 0) {
            throw std::runtime_error("failed to write PCD: " + output.string());
        }
        std::cout << "output: " << output << " points=" << merged.size() << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
