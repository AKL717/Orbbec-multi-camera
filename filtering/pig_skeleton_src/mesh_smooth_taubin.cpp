#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

struct Face {
    std::vector<int> v;
};

static bool loadOff(const fs::path& path, std::vector<Vec3>& verts, std::vector<Face>& faces) {
    std::ifstream in(path);
    if (!in) return false;
    std::string magic;
    in >> magic;
    if (magic != "OFF") return false;
    std::size_t nv = 0, nf = 0, ne = 0;
    in >> nv >> nf >> ne;
    verts.resize(nv);
    for (auto& v : verts) in >> v.x >> v.y >> v.z;
    faces.clear();
    faces.reserve(nf);
    for (std::size_t i = 0; i < nf; ++i) {
        int n = 0;
        in >> n;
        Face f;
        f.v.resize(static_cast<std::size_t>(std::max(n, 0)));
        for (int j = 0; j < n; ++j) in >> f.v[static_cast<std::size_t>(j)];
        if (n >= 3) faces.push_back(std::move(f));
    }
    return !verts.empty() && !faces.empty();
}

static void saveOff(const fs::path& path, const std::vector<Vec3>& verts, const std::vector<Face>& faces) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("failed to write OFF");
    out << "OFF\n";
    out << verts.size() << " " << faces.size() << " 0\n";
    out.setf(std::ios::fixed);
    out.precision(9);
    for (const auto& v : verts) out << v.x << " " << v.y << " " << v.z << "\n";
    for (const auto& f : faces) {
        out << f.v.size();
        for (int idx : f.v) out << " " << idx;
        out << "\n";
    }
}

static std::vector<std::vector<int>> buildAdjacency(
    const std::vector<Vec3>& verts,
    const std::vector<Face>& faces,
    std::vector<char>& boundary) {
    std::vector<std::set<int>> adjSet(verts.size());
    std::unordered_map<unsigned long long, int> edgeCount;
    edgeCount.reserve(faces.size() * 3);
    auto edgeKey = [](int a, int b) {
        const unsigned int lo = static_cast<unsigned int>(std::min(a, b));
        const unsigned int hi = static_cast<unsigned int>(std::max(a, b));
        return (static_cast<unsigned long long>(lo) << 32) | hi;
    };

    for (const auto& f : faces) {
        for (std::size_t i = 0; i < f.v.size(); ++i) {
            const int a = f.v[i];
            const int b = f.v[(i + 1) % f.v.size()];
            if (a < 0 || b < 0 || a >= static_cast<int>(verts.size()) || b >= static_cast<int>(verts.size())) continue;
            adjSet[static_cast<std::size_t>(a)].insert(b);
            adjSet[static_cast<std::size_t>(b)].insert(a);
            edgeCount[edgeKey(a, b)]++;
        }
    }

    boundary.assign(verts.size(), 0);
    for (const auto& kv : edgeCount) {
        if (kv.second != 1) continue;
        const int a = static_cast<int>(kv.first >> 32);
        const int b = static_cast<int>(kv.first & 0xffffffffu);
        if (a >= 0 && a < static_cast<int>(boundary.size())) boundary[static_cast<std::size_t>(a)] = 1;
        if (b >= 0 && b < static_cast<int>(boundary.size())) boundary[static_cast<std::size_t>(b)] = 1;
    }

    std::vector<std::vector<int>> adj(verts.size());
    for (std::size_t i = 0; i < verts.size(); ++i) {
        adj[i].assign(adjSet[i].begin(), adjSet[i].end());
    }
    return adj;
}

static void smoothPass(
    std::vector<Vec3>& verts,
    const std::vector<std::vector<int>>& adj,
    const std::vector<char>& boundary,
    double factor,
    bool keepBoundary) {
    std::vector<Vec3> next = verts;
    for (std::size_t i = 0; i < verts.size(); ++i) {
        if (keepBoundary && boundary[i]) continue;
        if (adj[i].empty()) continue;
        Vec3 avg;
        for (int nb : adj[i]) avg += verts[static_cast<std::size_t>(nb)];
        avg = avg * (1.0 / static_cast<double>(adj[i].size()));
        next[i] = verts[i] + (avg - verts[i]) * factor;
    }
    verts.swap(next);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mesh_smooth_taubin.exe input.off output.off [iterations=8] [lambda=0.45] [mu=-0.48] [keep_boundary=1]\n";
        return 2;
    }
    try {
        const fs::path input = argv[1];
        const fs::path output = argv[2];
        const int iterations = argc >= 4 ? std::max(0, std::atoi(argv[3])) : 8;
        const double lambda = argc >= 5 ? std::atof(argv[4]) : 0.45;
        const double mu = argc >= 6 ? std::atof(argv[5]) : -0.48;
        const bool keepBoundary = argc >= 7 ? std::atoi(argv[6]) != 0 : true;

        std::vector<Vec3> verts;
        std::vector<Face> faces;
        if (!loadOff(input, verts, faces)) {
            std::cerr << "[Error] Failed to read OFF: " << input << "\n";
            return 1;
        }
        std::vector<char> boundary;
        const auto adj = buildAdjacency(verts, faces, boundary);
        const std::size_t boundaryCount = static_cast<std::size_t>(std::count(boundary.begin(), boundary.end(), 1));

        for (int i = 0; i < iterations; ++i) {
            smoothPass(verts, adj, boundary, lambda, keepBoundary);
            smoothPass(verts, adj, boundary, mu, keepBoundary);
        }
        saveOff(output, verts, faces);
        std::cout << "input_mesh: " << input << "\n";
        std::cout << "vertices: " << verts.size() << " faces: " << faces.size() << " boundary_vertices: " << boundaryCount << "\n";
        std::cout << "iterations: " << iterations << " lambda: " << lambda << " mu: " << mu << " keep_boundary: " << keepBoundary << "\n";
        std::cout << "output_mesh: " << output << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
