#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace fs = std::filesystem;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using CloudPtr = Cloud::Ptr;

struct Vec2 {
    double x = 0.0, y = 0.0;
    Vec2 operator+(const Vec2& o) const { return {x+o.x, y+o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x-o.x, y-o.y}; }
    Vec2 operator*(double s) const { return {x*s, y*s}; }
};

static float percentile(std::vector<float> values, double q) {
    if (values.empty()) return 0.0f;
    std::sort(values.begin(), values.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size()-1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min<std::size_t>(lo+1, values.size()-1);
    const double t = pos - static_cast<double>(lo);
    return static_cast<float>(values[lo]*(1.0-t) + values[hi]*t);
}

static CloudPtr loadCloud(const fs::path& path) {
    auto cloud = CloudPtr(new Cloud);
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(path.string(), *cloud) != 0)
        throw std::runtime_error("failed to read: " + path.string());
    return cloud;
}

static void saveCloud(const fs::path& path, const Cloud& cloud) {
    fs::create_directories(path.parent_path());
    pcl::io::savePCDFileASCII(path.string(), cloud);
}

static void principalAxes(const std::vector<Vec2>& pts, Vec2& center, Vec2& axis0, Vec2& axis1) {
    center = {0.0, 0.0};
    for (const auto& p : pts) { center.x += p.x; center.y += p.y; }
    center.x /= static_cast<double>(pts.size());
    center.y /= static_cast<double>(pts.size());

    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto& p : pts) {
        const double dx = p.x - center.x, dy = p.y - center.y;
        cxx += dx*dx; cxy += dx*dy; cyy += dy*dy;
    }
    cxx /= static_cast<double>(pts.size());
    cxy /= static_cast<double>(pts.size());
    cyy /= static_cast<double>(pts.size());

    const double theta = 0.5 * std::atan2(2.0*cxy, cxx-cyy);
    axis0 = {std::cos(theta), std::sin(theta)};
    axis1 = {-axis0.y, axis0.x};
}

static Vec2 toLocal(const Vec2& p, const Vec2& center, const Vec2& axis0, const Vec2& axis1) {
    const double dx = p.x - center.x, dy = p.y - center.y;
    return {dx*axis0.x + dy*axis0.y, dx*axis1.x + dy*axis1.y};
}

static pcl::PointXYZ fromLocal(const Vec2& q, const Vec2& center, const Vec2& axis0, const Vec2& axis1, float z) {
    const double x = center.x + q.x*axis0.x + q.y*axis1.x;
    const double y = center.y + q.x*axis0.y + q.y*axis1.y;
    return pcl::PointXYZ(static_cast<float>(x), static_cast<float>(y), z);
}

static Vec2 closedCubicBSpline(const std::vector<Vec2>& ctrl, int i, double t) {
    const int n = static_cast<int>(ctrl.size());
    const Vec2& p0 = ctrl[(i-1+n)%n], &p1 = ctrl[i%n];
    const Vec2& p2 = ctrl[(i+1)%n], &p3 = ctrl[(i+2)%n];
    const double t2=t*t, t3=t2*t;
    return p0*((1.0-3.0*t+3.0*t2-t3)/6.0)
         + p1*((4.0-6.0*t2+3.0*t3)/6.0)
         + p2*((1.0+3.0*t+3.0*t2-3.0*t3)/6.0)
         + p3*(t3/6.0);
}

// Build closed NURBS curve from slice points and return per-angle radius lookup
static void buildClosedCurve(
    const std::vector<Vec2>& pts, const Vec2& center, const Vec2& axis0, const Vec2& axis1,
    int bins, std::vector<Vec2>& controlOut, std::vector<double>& radiusAtAngle) {
    constexpr double pi = 3.14159265358979323846;
    std::vector<std::vector<float>> radial(bins);

    for (const auto& p : pts) {
        Vec2 q = toLocal(p, center, axis0, axis1);
        double a = std::atan2(q.y, q.x);
        if (a < 0.0) a += 2.0*pi;
        int bin = static_cast<int>(std::floor(a / (2.0*pi) * bins));
        bin = std::clamp(bin, 0, bins-1);
        radial[bin].push_back(static_cast<float>(std::sqrt(q.x*q.x + q.y*q.y)));
    }

    radiusAtAngle.assign(bins, 0.0);
    for (int i = 0; i < bins; ++i) {
        if (!radial[i].empty())
            radiusAtAngle[i] = std::max(0.02, static_cast<double>(percentile(radial[i], 0.90)) * 1.12);
    }
    for (int i = 0; i < bins; ++i) {
        if (radiusAtAngle[i] > 0.0) continue;
        double sum=0.0; int cnt=0;
        for (int d=1; d<=bins/2 && cnt<2; ++d) {
            int a=(i-d+bins)%bins, b=(i+d)%bins;
            if (radiusAtAngle[a]>0.0) { sum+=radiusAtAngle[a]; ++cnt; }
            if (radiusAtAngle[b]>0.0) { sum+=radiusAtAngle[b]; ++cnt; }
        }
        radiusAtAngle[i] = cnt>0 ? sum/cnt : 0.05;
    }

    // Light smoothing
    std::vector<double> smooth = radiusAtAngle;
    for (int pass=0; pass<2; ++pass) {
        for (int i=0; i<bins; ++i) {
            smooth[i] = radiusAtAngle[(i-1+bins)%bins]*0.25 + radiusAtAngle[i]*0.5 + radiusAtAngle[(i+1)%bins]*0.25;
        }
        radiusAtAngle = smooth;
    }

    controlOut.clear(); controlOut.reserve(bins);
    for (int i=0; i<bins; ++i) {
        const double a = (i+0.5)/bins * 2.0*pi;
        const double r = std::clamp(radiusAtAngle[i], 0.02, 0.35);
        controlOut.push_back({r*std::cos(a), r*std::sin(a)});
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: trunk_aux_points.exe trunk.pcd output_dir stem "
                     "[num_slices=10] [aux_per_slice=3000] [lambda_start=0.35] [lambda_end=0.90]\n";
        return 2;
    }

    const fs::path trunkPath = argv[1], outputDir = argv[2];
    const std::string stem = argv[3];
    const int numSlices = argc>=5 ? std::atoi(argv[4]) : 10;
    const int auxPerSlice = argc>=6 ? std::atoi(argv[5]) : 3000;
    const double lambdaStart = argc>=7 ? std::atof(argv[6]) : 0.35;
    const double lambdaEnd = argc>=8 ? std::atof(argv[7]) : 0.90;

    fs::create_directories(outputDir);
    auto trunk = loadCloud(trunkPath);

    std::vector<float> zs;
    for (const auto& p : *trunk) if (std::isfinite(p.z)) zs.push_back(p.z);
    if (zs.empty()) { std::cerr << "empty trunk\n"; return 1; }

    const float zMin = percentile(zs, 0.02), zMax = percentile(zs, 0.98);
    const float zRange = zMax - zMin;
    if (zRange <= 0.0f) { std::cerr << "trunk too flat\n"; return 1; }

    constexpr double pi = 3.14159265358979323846;
    const int bins = 72;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    Cloud allAux, curveCloud;
    std::ofstream log(outputDir / "trunk_aux_summary.txt");
    log << std::fixed << std::setprecision(6);

    for (int si = 0; si < numSlices; ++si) {
        const double t = lambdaStart + (lambdaEnd-lambdaStart)*si/(numSlices-1);
        const float sliceZ = zMin + static_cast<float>(t)*zRange;
        const float halfW = std::max(0.015f, zRange*0.02f);

        std::vector<Vec2> pts;
        for (const auto& p : *trunk)
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)
                && std::fabs(p.z-sliceZ) <= halfW)
                pts.push_back({static_cast<double>(p.x), static_cast<double>(p.y)});
        if (pts.size() < 40) continue;

        Vec2 center, axis0, axis1;
        principalAxes(pts, center, axis0, axis1);

        std::vector<Vec2> controls;
        std::vector<double> radiusAtAngle;
        buildClosedCurve(pts, center, axis0, axis1, bins, controls, radiusAtAngle);

        // Save curve boundary points
        for (int i = 0; i < bins; i += 2) {
            const double a = (i+0.5)/bins * 2.0*pi;
            const double r = radiusAtAngle[i];
            curveCloud.push_back(fromLocal({r*std::cos(a), r*std::sin(a)}, center, axis0, axis1, sliceZ));
        }

        // POLAR sampling: pick random angle, random radius within that angle's limit
        // This produces a naturally elliptical distribution, not rectangular
        int accepted = 0;
        for (int attempt = 0; attempt < auxPerSlice*20 && accepted < auxPerSlice; ++attempt) {
            const double theta = uni(rng) * 2.0 * pi;
            const int bin = std::clamp(static_cast<int>(std::floor(theta/(2.0*pi)*bins)), 0, bins-1);
            const double rMax = radiusAtAngle[bin] * 0.95;  // slight inward margin
            const double r = std::sqrt(uni(rng)) * rMax;  // sqrt for uniform area sampling
            const Vec2 q{r*std::cos(theta), r*std::sin(theta)};

            // Reject if too close to existing surface points
            bool tooClose = false;
            for (const auto& p : pts) {
                const Vec2 lp = toLocal(p, center, axis0, axis1);
                double dx = q.x-lp.x, dy = q.y-lp.y;
                if (dx*dx+dy*dy < 0.0009) { tooClose=true; break; }
            }
            if (tooClose) continue;
            allAux.push_back(fromLocal(q, center, axis0, axis1, sliceZ));
            ++accepted;
        }
        log << "slice" << si << " z=" << sliceZ << " trunk_pts=" << pts.size() << " aux=" << accepted << "\n";
    }

    allAux.width = allAux.size(); allAux.height = 1; allAux.is_dense = false;
    curveCloud.width = curveCloud.size(); curveCloud.height = 1; curveCloud.is_dense = false;
    saveCloud(outputDir / (stem + "_trunk_aux.pcd"), allAux);
    saveCloud(outputDir / (stem + "_trunk_curve.pcd"), curveCloud);
    std::cout << "trunk_aux_points: " << allAux.size() << " curve_points: " << curveCloud.size() << "\n";
    return 0;
}
