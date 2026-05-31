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
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(double s) const { return {x*s, y*s, z*s}; }
    Vec3& operator+=(const Vec3& o) { x+=o.x; y+=o.y; z+=o.z; return *this; }
};
static double norm(const Vec3& v) { return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z); }

struct Face { std::vector<int> v; };

static bool loadOff(const fs::path& path, std::vector<Vec3>& verts, std::vector<Face>& faces) {
    std::ifstream in(path); if (!in) return false;
    std::string magic; in >> magic;
    if (magic != "OFF") return false;
    std::size_t nv=0, nf=0, ne=0; in >> nv >> nf >> ne;
    verts.resize(nv);
    for (auto& v : verts) in >> v.x >> v.y >> v.z;
    faces.clear(); faces.reserve(nf);
    for (std::size_t i=0; i<nf; ++i) {
        int n=0; in >> n;
        Face f; f.v.resize(std::max(n,0));
        for (int j=0; j<n; ++j) in >> f.v[j];
        if (n>=3) faces.push_back(std::move(f));
    }
    return !verts.empty() && !faces.empty();
}

static void saveOff(const fs::path& path, const std::vector<Vec3>& verts, const std::vector<Face>& faces) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path); if (!out) throw std::runtime_error("failed to write OFF");
    out << "OFF\n" << verts.size() << " " << faces.size() << " 0\n";
    out.setf(std::ios::fixed); out.precision(9);
    for (const auto& v : verts) out << v.x << " " << v.y << " " << v.z << "\n";
    for (const auto& f : faces) {
        out << f.v.size();
        for (int idx : f.v) out << " " << idx;
        out << "\n";
    }
}

static std::vector<std::vector<int>> buildAdjacency(
    const std::vector<Vec3>& verts, const std::vector<Face>& faces) {
    std::vector<std::set<int>> adjSet(verts.size());
    for (const auto& f : faces) {
        for (std::size_t i=0; i<f.v.size(); ++i) {
            const int a=f.v[i], b=f.v[(i+1)%f.v.size()];
            if (a<0||b<0||a>=static_cast<int>(verts.size())||b>=static_cast<int>(verts.size())) continue;
            adjSet[a].insert(b); adjSet[b].insert(a);
        }
    }
    std::vector<std::vector<int>> adj(verts.size());
    for (std::size_t i=0; i<verts.size(); ++i)
        adj[i].assign(adjSet[i].begin(), adjSet[i].end());
    return adj;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mesh_spike_removal.exe input.off output.off [threshold_sigma=2.5] [passes=3]\n"
                     "  threshold_sigma: remove vertices farther than sigma*local_stddev from neighbors\n"
                     "  passes: number of detection+removal passes\n";
        return 2;
    }
    try {
        const fs::path input=argv[1], output=argv[2];
        const double sigma = argc>=4 ? std::atof(argv[3]) : 2.5;
        const int passes = argc>=5 ? std::atoi(argv[4]) : 3;

        std::vector<Vec3> verts; std::vector<Face> faces;
        if (!loadOff(input, verts, faces)) { std::cerr << "Failed to read OFF\n"; return 1; }
        auto adj = buildAdjacency(verts, faces);

        std::vector<char> isBoundary(verts.size(), 0);
        {
            std::unordered_map<unsigned long long, int> edgeCount;
            for (const auto& f : faces) {
                for (std::size_t i=0; i<f.v.size(); ++i) {
                    const int a=f.v[i], b=f.v[(i+1)%f.v.size()];
                    unsigned int lo=std::min(a,b), hi=std::max(a,b);
                    edgeCount[(static_cast<unsigned long long>(lo)<<32)|hi]++;
                }
            }
            for (const auto& kv : edgeCount) {
                if (kv.second!=1) continue;
                int a=static_cast<int>(kv.first>>32), b=static_cast<int>(kv.first&0xffffffffu);
                if (a>=0 && a<static_cast<int>(isBoundary.size())) isBoundary[a]=1;
                if (b>=0 && b<static_cast<int>(isBoundary.size())) isBoundary[b]=1;
            }
        }

        int totalMoved = 0;
        for (int pass=0; pass<passes; ++pass) {
            // Compute per-vertex: distance to neighbor centroid, and local mean/stddev of those distances
            std::vector<double> distToCentroid(verts.size(), 0.0);
            std::vector<double> localMeanEdge(verts.size(), 0.0);
            for (std::size_t i=0; i<verts.size(); ++i) {
                if (adj[i].empty()) continue;
                Vec3 centroid{0,0,0};
                double sumEdge=0.0;
                for (int nb : adj[i]) {
                    centroid += verts[nb];
                    sumEdge += norm(verts[i] - verts[nb]);
                }
                centroid = centroid * (1.0/adj[i].size());
                distToCentroid[i] = norm(verts[i] - centroid);
                localMeanEdge[i] = sumEdge / adj[i].size();
            }

            // Compute global median of localMeanEdge as reference
            std::vector<double> sortedEdge = localMeanEdge;
            std::sort(sortedEdge.begin(), sortedEdge.end());
            double globalMedianEdge = sortedEdge[sortedEdge.size()/2];

            // For each vertex, compare its distToCentroid against local statistics
            // Use localMeanEdge as the expected deviation scale
            std::vector<Vec3> newVerts = verts;
            int moved=0;
            for (std::size_t i=0; i<verts.size(); ++i) {
                if (isBoundary[i]) continue;
                if (adj[i].empty()) continue;
                double expectedDev = std::max(localMeanEdge[i] * 0.5, globalMedianEdge * 0.3);
                if (expectedDev < 1e-9) continue;
                double ratio = distToCentroid[i] / expectedDev;
                if (ratio > sigma) {
                    // This vertex is a spike - move it toward neighbor centroid
                    Vec3 centroid{0,0,0};
                    for (int nb : adj[i]) centroid += verts[nb];
                    centroid = centroid * (1.0/adj[i].size());
                    // Move 70% toward centroid for spikes
                    double t = std::min(0.85, (ratio - sigma) / ratio);
                    newVerts[i] = verts[i] + (centroid - verts[i]) * t;
                    ++moved;
                }
            }
            verts.swap(newVerts);
            totalMoved += moved;
            std::cout << "pass " << (pass+1) << ": moved " << moved << " spike vertices\n";
        }

        saveOff(output, verts, faces);
        std::cout << "input: " << input << " vertices=" << verts.size() << " faces=" << faces.size() << "\n";
        std::cout << "total_spikes_removed: " << totalMoved << "\n";
        std::cout << "output: " << output << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
