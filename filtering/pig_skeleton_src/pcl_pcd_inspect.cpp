#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static double percentile(std::vector<float> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1);
    const std::size_t i = static_cast<std::size_t>(pos);
    const std::size_t j = std::min<std::size_t>(i + 1, values.size() - 1);
    const double t = pos - static_cast<double>(i);
    return values[i] * (1.0 - t) + values[j] * t;
}

static void writeAsciiPcd(const fs::path& path, const std::vector<pcl::PointXYZ>& pts) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n";
    out << "WIDTH " << pts.size() << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n";
    out << "POINTS " << pts.size() << "\nDATA ascii\n";
    out << std::fixed << std::setprecision(8);
    for (const auto& p : pts) out << p.x << ' ' << p.y << ' ' << p.z << '\n';
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: pcl_pcd_inspect.exe input.pcd [output_ascii.pcd]\n";
        return 2;
    }

    const fs::path input = argv[1];
    const fs::path output = argc >= 3
        ? fs::path(argv[2])
        : input.parent_path() / (input.stem().string() + "_pcl_ascii.pcd");

    pcl::PointCloud<pcl::PointXYZ> cloud;
    const int rc = pcl::io::loadPCDFile(input.string(), cloud);
    if (rc < 0) {
        std::cerr << "[Error] PCL failed to read: " << input << " rc=" << rc << "\n";
        return 1;
    }

    std::vector<pcl::PointXYZ> finite;
    finite.reserve(cloud.size());
    std::vector<float> xs, ys, zs;
    std::size_t finite10m = 0;
    std::size_t zeroLine = 0;
    for (const auto& p : cloud.points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        finite.push_back(p);
        xs.push_back(p.x);
        ys.push_back(p.y);
        zs.push_back(p.z);
        if (std::fabs(p.x) < 10.0f && std::fabs(p.y) < 10.0f && std::fabs(p.z) < 10.0f) ++finite10m;
        if (std::fabs(p.y) < 1e-4f && std::fabs(p.z) < 0.01f) ++zeroLine;
    }

    std::cout << "input: " << input << "\n";
    std::cout << "points: " << cloud.size() << "\n";
    std::cout << "finite: " << finite.size() << "\n";
    std::cout << "finite_abs_lt_10m: " << finite10m << "\n";
    std::cout << "zero_line_y0_z0: " << zeroLine << "\n";
    auto printAxis = [](const char* name, std::vector<float> vals) {
        std::cout << name
                  << " min=" << percentile(vals, 0.00)
                  << " p01=" << percentile(vals, 0.01)
                  << " p05=" << percentile(vals, 0.05)
                  << " p50=" << percentile(vals, 0.50)
                  << " p95=" << percentile(vals, 0.95)
                  << " p99=" << percentile(vals, 0.99)
                  << " max=" << percentile(vals, 1.00) << "\n";
    };
    printAxis("x", xs);
    printAxis("y", ys);
    printAxis("z", zs);

    writeAsciiPcd(output, finite);
    std::cout << "saved_ascii: " << output << "\n";
    return 0;
}
