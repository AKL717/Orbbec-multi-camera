#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Vec3 {
    double x = 0, y = 0, z = 0;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};

static Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static double norm(const Vec3& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

struct Face {
    int a = 0, b = 0, c = 0;
    double area = 0.0;
};

static bool loadOff(const fs::path& path, std::vector<Vec3>& verts, std::vector<Face>& faces) {
    std::ifstream in(path);
    if (!in) return false;
    std::string magic;
    in >> magic;
    if (magic != "OFF") {
        std::cerr << "[Error] Not an OFF file: " << path << "\n";
        return false;
    }
    std::size_t nv = 0, nf = 0, ne = 0;
    in >> nv >> nf >> ne;
    verts.resize(nv);
    for (auto& v : verts) in >> v.x >> v.y >> v.z;
    faces.reserve(nf);
    for (std::size_t i = 0; i < nf; ++i) {
        int n = 0;
        in >> n;
        std::vector<int> idx(static_cast<std::size_t>(std::max(n, 0)));
        for (int j = 0; j < n; ++j) in >> idx[static_cast<std::size_t>(j)];
        if (n < 3) continue;
        for (int j = 1; j + 1 < n; ++j) {
            Face f{idx[0], idx[static_cast<std::size_t>(j)], idx[static_cast<std::size_t>(j + 1)], 0.0};
            const Vec3 e1 = verts[static_cast<std::size_t>(f.b)] - verts[static_cast<std::size_t>(f.a)];
            const Vec3 e2 = verts[static_cast<std::size_t>(f.c)] - verts[static_cast<std::size_t>(f.a)];
            f.area = norm(cross(e1, e2)) * 0.5;
            if (f.area > 1e-14) faces.push_back(f);
        }
    }
    return !verts.empty() && !faces.empty();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mesh_to_pointcloud.exe input.off output.pcd [samples=300000]\n";
        return 2;
    }
    const fs::path input = argv[1];
    const fs::path output = argv[2];
    const int samples = argc >= 4 ? std::max(1000, std::atoi(argv[3])) : 300000;

    std::vector<Vec3> verts;
    std::vector<Face> faces;
    if (!loadOff(input, verts, faces)) {
        std::cerr << "[Error] Failed to read OFF: " << input << "\n";
        return 1;
    }

    std::vector<double> cumulative;
    cumulative.reserve(faces.size());
    double total = 0.0;
    for (const auto& f : faces) {
        total += f.area;
        cumulative.push_back(total);
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    pcl::PointCloud<pcl::PointXYZ> cloud;
    cloud.reserve(static_cast<std::size_t>(samples));
    for (int i = 0; i < samples; ++i) {
        const double r = uni(rng) * total;
        const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), r);
        const std::size_t fi = static_cast<std::size_t>(std::distance(cumulative.begin(), it));
        const Face& f = faces[std::min(fi, faces.size() - 1)];
        const Vec3& a = verts[static_cast<std::size_t>(f.a)];
        const Vec3& b = verts[static_cast<std::size_t>(f.b)];
        const Vec3& c = verts[static_cast<std::size_t>(f.c)];
        double u = uni(rng);
        double v = uni(rng);
        if (u + v > 1.0) {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        const Vec3 p = a + (b - a) * u + (c - a) * v;
        cloud.push_back(pcl::PointXYZ(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)));
    }
    cloud.width = static_cast<std::uint32_t>(cloud.size());
    cloud.height = 1;
    cloud.is_dense = true;
    fs::create_directories(output.parent_path());
    if (pcl::io::savePCDFileASCII(output.string(), cloud) != 0) {
        std::cerr << "[Error] Failed to write PCD: " << output << "\n";
        return 3;
    }
    std::cout << "input_mesh: " << input << "\n";
    std::cout << "vertices: " << verts.size() << " faces: " << faces.size() << "\n";
    std::cout << "sampled_points: " << cloud.size() << "\n";
    std::cout << "output_pcd: " << output << "\n";
    return 0;
}
