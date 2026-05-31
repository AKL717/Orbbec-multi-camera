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
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using CloudPtr = Cloud::Ptr;

struct Stats {
    float minZ = 0.0f;
    float maxZ = 0.0f;
    float p01Z = 0.0f;
    float p99Z = 0.0f;
};

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
};

static float percentile(std::vector<float> values, double q) {
    if (values.empty()) return 0.0f;
    std::sort(values.begin(), values.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    const double t = pos - static_cast<double>(lo);
    return static_cast<float>(static_cast<double>(values[lo]) * (1.0 - t) + static_cast<double>(values[hi]) * t);
}

static Stats computeStats(const Cloud& cloud) {
    std::vector<float> z;
    z.reserve(cloud.size());
    for (const auto& p : cloud) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) z.push_back(p.z);
    }
    Stats s;
    if (z.empty()) return s;
    const auto [minIt, maxIt] = std::minmax_element(z.begin(), z.end());
    s.minZ = *minIt;
    s.maxZ = *maxIt;
    s.p01Z = percentile(z, 0.01);
    s.p99Z = percentile(z, 0.99);
    return s;
}

static CloudPtr loadCloud(const fs::path& path) {
    auto cloud = CloudPtr(new Cloud);
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(path.string(), *cloud) != 0) {
        throw std::runtime_error("failed to read PCD: " + path.string());
    }
    return cloud;
}

static void saveCloud(const fs::path& path, const Cloud& cloud) {
    fs::create_directories(path.parent_path());
    if (pcl::io::savePCDFileASCII(path.string(), cloud) != 0) {
        throw std::runtime_error("failed to write PCD: " + path.string());
    }
}

static std::vector<float> zValues(const Cloud& cloud) {
    std::vector<float> z;
    z.reserve(cloud.size());
    for (const auto& p : cloud) {
        if (std::isfinite(p.z)) z.push_back(p.z);
    }
    return z;
}

static std::vector<pcl::PointXYZ> selectSection(const Cloud& leg, float sectionZ, float halfThickness) {
    std::vector<pcl::PointXYZ> pts;
    for (const auto& p : leg) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)
            && std::fabs(p.z - sectionZ) <= halfThickness) {
            pts.push_back(p);
        }
    }
    return pts;
}

static std::vector<pcl::PointXYZ> upperFallbackSection(const Cloud& leg, float qLow) {
    std::vector<pcl::PointXYZ> pts;
    for (const auto& p : leg) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z >= qLow) {
            pts.push_back(p);
        }
    }
    return pts;
}

static void principalAxes(const std::vector<pcl::PointXYZ>& pts, Vec2& center, Vec2& axis0, Vec2& axis1) {
    center = {0.0, 0.0};
    for (const auto& p : pts) {
        center.x += p.x;
        center.y += p.y;
    }
    center.x /= static_cast<double>(pts.size());
    center.y /= static_cast<double>(pts.size());

    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto& p : pts) {
        const double dx = static_cast<double>(p.x) - center.x;
        const double dy = static_cast<double>(p.y) - center.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    cxx /= static_cast<double>(pts.size());
    cxy /= static_cast<double>(pts.size());
    cyy /= static_cast<double>(pts.size());

    const double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
    axis0 = {std::cos(theta), std::sin(theta)};
    axis1 = {-axis0.y, axis0.x};
}

static double projectedRadius(
    const std::vector<pcl::PointXYZ>& pts,
    const Vec2& center,
    const Vec2& axis,
    double fallbackRadius) {
    std::vector<float> values;
    values.reserve(pts.size());
    for (const auto& p : pts) {
        const double dx = static_cast<double>(p.x) - center.x;
        const double dy = static_cast<double>(p.y) - center.y;
        values.push_back(static_cast<float>(std::fabs(dx * axis.x + dy * axis.y)));
    }
    return std::max(static_cast<double>(percentile(values, 0.95)) * 1.18, fallbackRadius);
}

static Vec2 toLocal(const pcl::PointXYZ& p, const Vec2& center, const Vec2& axis0, const Vec2& axis1) {
    const double dx = static_cast<double>(p.x) - center.x;
    const double dy = static_cast<double>(p.y) - center.y;
    return {dx * axis0.x + dy * axis0.y, dx * axis1.x + dy * axis1.y};
}

static pcl::PointXYZ fromLocal(const Vec2& p, const Vec2& center, const Vec2& axis0, const Vec2& axis1, float z) {
    const double x = center.x + p.x * axis0.x + p.y * axis1.x;
    const double y = center.y + p.x * axis0.y + p.y * axis1.y;
    return pcl::PointXYZ(static_cast<float>(x), static_cast<float>(y), z);
}

static Vec2 closedCubicBSplinePoint(const std::vector<Vec2>& ctrl, int i, double t) {
    const int n = static_cast<int>(ctrl.size());
    const Vec2& p0 = ctrl[static_cast<std::size_t>((i - 1 + n) % n)];
    const Vec2& p1 = ctrl[static_cast<std::size_t>(i % n)];
    const Vec2& p2 = ctrl[static_cast<std::size_t>((i + 1) % n)];
    const Vec2& p3 = ctrl[static_cast<std::size_t>((i + 2) % n)];
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double b0 = (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0;
    const double b1 = (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0;
    const double b2 = (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0;
    const double b3 = t3 / 6.0;
    return p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
}

static bool pointInPolygon(const Vec2& p, const std::vector<Vec2>& poly) {
    bool inside = false;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const Vec2& a = poly[i];
        const Vec2& b = poly[j];
        const bool cross = ((a.y > p.y) != (b.y > p.y))
            && (p.x < (b.x - a.x) * (p.y - a.y) / ((b.y - a.y) + 1e-12) + a.x);
        if (cross) inside = !inside;
    }
    return inside;
}

static std::vector<Vec2> buildClosedNurbsLikeCurve(
    const std::vector<pcl::PointXYZ>& section,
    const Vec2& center,
    const Vec2& axis0,
    const Vec2& axis1,
    int bins,
    int curveSamples,
    std::vector<Vec2>& controlOut) {
    constexpr double pi = 3.14159265358979323846;
    std::vector<std::vector<float>> radial(static_cast<std::size_t>(bins));
    for (const auto& p : section) {
        const Vec2 q = toLocal(p, center, axis0, axis1);
        double a = std::atan2(q.y, q.x);
        if (a < 0.0) a += 2.0 * pi;
        int bin = static_cast<int>(std::floor(a / (2.0 * pi) * bins));
        bin = std::clamp(bin, 0, bins - 1);
        radial[static_cast<std::size_t>(bin)].push_back(static_cast<float>(std::sqrt(q.x * q.x + q.y * q.y)));
    }

    controlOut.clear();
    controlOut.reserve(static_cast<std::size_t>(bins));
    std::vector<double> radii(static_cast<std::size_t>(bins), 0.0);
    for (int i = 0; i < bins; ++i) {
        if (!radial[static_cast<std::size_t>(i)].empty()) {
            radii[static_cast<std::size_t>(i)] =
                std::max(0.012, static_cast<double>(percentile(radial[static_cast<std::size_t>(i)], 0.90)) * 1.08);
        }
    }
    for (int i = 0; i < bins; ++i) {
        if (radii[static_cast<std::size_t>(i)] > 0.0) continue;
        double sum = 0.0;
        int count = 0;
        for (int d = 1; d <= bins / 2 && count < 2; ++d) {
            const int a = (i - d + bins) % bins;
            const int b = (i + d) % bins;
            if (radii[static_cast<std::size_t>(a)] > 0.0) {
                sum += radii[static_cast<std::size_t>(a)];
                ++count;
            }
            if (radii[static_cast<std::size_t>(b)] > 0.0) {
                sum += radii[static_cast<std::size_t>(b)];
                ++count;
            }
        }
        radii[static_cast<std::size_t>(i)] = count > 0 ? sum / static_cast<double>(count) : 0.025;
    }

    // Light circular smoothing avoids jagged control polygons from sparse depth samples.
    std::vector<double> smooth = radii;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < bins; ++i) {
            const double prev = radii[static_cast<std::size_t>((i - 1 + bins) % bins)];
            const double cur = radii[static_cast<std::size_t>(i)];
            const double next = radii[static_cast<std::size_t>((i + 1) % bins)];
            smooth[static_cast<std::size_t>(i)] = prev * 0.25 + cur * 0.5 + next * 0.25;
        }
        radii = smooth;
    }

    for (int i = 0; i < bins; ++i) {
        const double a = (static_cast<double>(i) + 0.5) / static_cast<double>(bins) * 2.0 * pi;
        const double r = std::clamp(radii[static_cast<std::size_t>(i)], 0.012, 0.14);
        controlOut.push_back({r * std::cos(a), r * std::sin(a)});
    }

    std::vector<Vec2> curve;
    curve.reserve(static_cast<std::size_t>(curveSamples));
    const int perSeg = std::max(2, curveSamples / bins);
    for (int i = 0; i < bins; ++i) {
        for (int j = 0; j < perSeg; ++j) {
            curve.push_back(closedCubicBSplinePoint(controlOut, i, static_cast<double>(j) / static_cast<double>(perSeg)));
        }
    }
    return curve;
}

static void appendAuxiliaryNurbsSection(
    Cloud& aux,
    Cloud& curveCloud,
    const std::vector<pcl::PointXYZ>& section,
    float z,
    int samples,
    int legIndex,
    std::ostream& log) {
    if (section.size() < 20 || samples <= 0) return;

    Vec2 center, axis0, axis1;
    principalAxes(section, center, axis0, axis1);

    std::vector<Vec2> controls;
    std::vector<Vec2> curve = buildClosedNurbsLikeCurve(section, center, axis0, axis1, 36, 360, controls);
    if (curve.size() < 8) return;

    for (const auto& q : curve) {
        curveCloud.push_back(fromLocal(q, center, axis0, axis1, z));
    }

    // Precompute per-angle radii from control points for polar sampling
    constexpr double pi = 3.14159265358979323846;
    const int nbins = static_cast<int>(controls.size());
    std::vector<double> radii(nbins);
    for (int i = 0; i < nbins; ++i)
        radii[i] = std::max(0.005, std::sqrt(controls[i].x*controls[i].x + controls[i].y*controls[i].y));

    std::mt19937 rng(static_cast<std::uint32_t>(20260508 + legIndex * 97));
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int accepted = 0;
    int guard = 0;
    for (int i = 0; i < samples; ++i) {
        for (; guard < samples * 80; ++guard) {
            const double theta = uni(rng) * 2.0 * pi;
            const int bin = static_cast<int>(std::floor(theta / (2.0*pi) * nbins));
            const int b0 = (bin + nbins) % nbins;
            const int b1 = (bin + 1) % nbins;
            const double t = theta / (2.0*pi) * nbins - std::floor(theta / (2.0*pi) * nbins);
            const double rMax = radii[b0]*(1.0-t) + radii[b1]*t;
            const double r = std::sqrt(uni(rng)) * rMax * 0.92;
            const Vec2 q{r*std::cos(theta), r*std::sin(theta)};
            if (!pointInPolygon(q, curve)) continue;
            aux.push_back(fromLocal(q, center, axis0, axis1, z));
            ++accepted;
            ++guard;
            break;
        }
    }

    log << "leg" << legIndex << ": section_points=" << section.size()
        << " section_z=" << std::fixed << std::setprecision(4) << z
        << " center=(" << center.x << "," << center.y << ")"
        << " nurbs_controls=" << controls.size()
        << " nurbs_curve_points=" << curve.size()
        << " aux=" << accepted << "\n";
}

static void appendAuxiliaryNurbsTube(
    Cloud& aux,
    Cloud& curveCloud,
    const Cloud& leg,
    const std::vector<pcl::PointXYZ>& topSection,
    float zLow,
    float zHigh,
    float sliceHalf,
    int samples,
    int legIndex,
    std::ostream& log) {
    if (topSection.size() < 20 || samples <= 0 || zHigh <= zLow) return;

    Vec2 topCenter, topAxis0, topAxis1;
    principalAxes(topSection, topCenter, topAxis0, topAxis1);
    std::vector<Vec2> topControls;
    const std::vector<Vec2> topCurve = buildClosedNurbsLikeCurve(topSection, topCenter, topAxis0, topAxis1, 36, 360, topControls);
    if (topCurve.size() < 8) return;

    std::vector<pcl::PointXYZ> footBand;
    for (const auto& p : leg) {
        if (p.z <= zLow + (zHigh - zLow) * 0.18f) footBand.push_back(p);
    }
    Vec2 footCenter = topCenter;
    if (footBand.size() >= 10) {
        Vec2 dummy0, dummy1;
        principalAxes(footBand, footCenter, dummy0, dummy1);
    }

    struct LayerCurve {
        float z = 0.0f;
        Vec2 center;
        Vec2 axis0;
        Vec2 axis1;
        std::vector<Vec2> curve;
    };

    const int layers = 17;
    std::vector<LayerCurve> layerCurves;
    layerCurves.reserve(layers);
    for (int li = 0; li < layers; ++li) {
        const double t = static_cast<double>(li) / static_cast<double>(layers - 1);
        const float z = static_cast<float>(zLow + (zHigh - zLow) * t);
        auto section = selectSection(leg, z, std::max(sliceHalf * 0.75f, 0.012f));

        LayerCurve lc;
        lc.z = z;
        if (section.size() >= 45) {
            principalAxes(section, lc.center, lc.axis0, lc.axis1);
            std::vector<Vec2> controls;
            lc.curve = buildClosedNurbsLikeCurve(section, lc.center, lc.axis0, lc.axis1, 36, 360, controls);
        } else {
            lc.center = footCenter * (1.0 - t) + topCenter * t;
            lc.axis0 = topAxis0;
            lc.axis1 = topAxis1;
            const double scale = 0.78 + 0.22 * t;
            lc.curve.reserve(topCurve.size());
            for (const auto& q : topCurve) lc.curve.push_back(q * scale);
        }
        if (lc.curve.size() < 8) continue;

        // Boundary scaffold: these are also included in aux, not only visualized.
        for (std::size_t ci = 0; ci < lc.curve.size(); ci += 2) {
            const auto p = fromLocal(lc.curve[ci], lc.center, lc.axis0, lc.axis1, lc.z);
            curveCloud.push_back(p);
            aux.push_back(p);
        }
        layerCurves.push_back(std::move(lc));
    }

    if (layerCurves.empty()) return;

    std::mt19937 rng(static_cast<std::uint32_t>(20260508 + legIndex * 193));
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int accepted = 0;
    int guard = 0;
    for (int i = 0; i < samples; ++i) {
        const std::size_t li = static_cast<std::size_t>(std::min<int>(
            static_cast<int>(layerCurves.size()) - 1,
            static_cast<int>(uni(rng) * static_cast<double>(layerCurves.size()))));
        const auto& lc = layerCurves[li];
        // Polar sampling using curve points as per-angle radius lookup
        constexpr double pi = 3.14159265358979323846;
        const int ncp = static_cast<int>(lc.curve.size());
        for (; guard < samples * 100; ++guard) {
            const double theta = uni(rng) * 2.0 * pi;
            const int idx = static_cast<int>(std::floor(theta / (2.0*pi) * ncp));
            const int i0 = (idx + ncp) % ncp;
            const int i1 = (idx + 1) % ncp;
            const double t = theta / (2.0*pi) * ncp - std::floor(theta / (2.0*pi) * ncp);
            const double r0 = std::sqrt(lc.curve[i0].x*lc.curve[i0].x + lc.curve[i0].y*lc.curve[i0].y);
            const double r1 = std::sqrt(lc.curve[i1].x*lc.curve[i1].x + lc.curve[i1].y*lc.curve[i1].y);
            const double rMax = r0*(1.0-t) + r1*t;
            const double r = std::sqrt(uni(rng)) * rMax * 0.92;
            const Vec2 q{r*std::cos(theta), r*std::sin(theta)};
            if (!pointInPolygon(q, lc.curve)) continue;
            aux.push_back(fromLocal(q, lc.center, lc.axis0, lc.axis1, lc.z));
            ++accepted;
            ++guard;
            break;
        }
    }

    // Light vertical side scaffold links adjacent closed curves; this is the
    // missing ingredient for sparse leg scans where one side of a leg is absent.
    for (std::size_t li = 1; li < layerCurves.size(); ++li) {
        const auto& a = layerCurves[li - 1];
        const auto& b = layerCurves[li];
        const std::size_t n = std::min(a.curve.size(), b.curve.size());
        if (n < 8) continue;
        for (std::size_t ci = 0; ci < n; ci += 3) {
            for (int sj = 1; sj <= 5; ++sj) {
                const double t = static_cast<double>(sj) / 6.0;
                const Vec2 q = a.curve[ci] * (1.0 - t) + b.curve[ci] * t;
                const Vec2 center = a.center * (1.0 - t) + b.center * t;
                const float z = static_cast<float>(a.z * (1.0 - t) + b.z * t);
                aux.push_back(fromLocal(q, center, a.axis0, a.axis1, z));
            }
        }
    }

    log << "leg" << legIndex << ": tube_layers=" << layerCurves.size()
        << " z_low=" << zLow
        << " z_high=" << zHigh
        << " tube_random_aux=" << accepted
        << " aux_total_now=" << aux.size()
        << "\n";
}

static fs::path findLegPath(const fs::path& partsDir, const std::string& stem, int index) {
    const fs::path direct = partsDir / (stem + "_leg" + std::to_string(index) + ".pcd");
    if (fs::exists(direct)) return direct;
    for (const auto& entry : fs::directory_iterator(partsDir)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        const std::string suffix = "_leg" + std::to_string(index) + ".pcd";
        if (name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix) {
            return entry.path();
        }
    }
    return {};
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: stepwise_aux_points.exe original.pcd parts_dir output_dir stem "
                     "[height_ratio=0.333] [slice_half=0.025] [aux_per_leg=12000]\n";
        return 2;
    }

    try {
        const fs::path originalPath = argv[1];
        const fs::path partsDir = argv[2];
        const fs::path outputDir = argv[3];
        const std::string stem = argv[4];
        const double heightRatio = argc >= 6 ? std::atof(argv[5]) : 0.333;
        const float sliceHalf = argc >= 7 ? static_cast<float>(std::atof(argv[6])) : 0.025f;
        const int auxPerLeg = argc >= 8 ? std::max(1000, std::atoi(argv[7])) : 12000;

        fs::create_directories(outputDir);
        std::ofstream log(outputDir / "stepwise_aux_summary.txt");
        if (!log) throw std::runtime_error("failed to create summary file");

        auto original = loadCloud(originalPath);
        const Stats originalStats = computeStats(*original);
        const float robustMin = originalStats.p01Z;
        const float robustMax = originalStats.p99Z;
        const float targetSliceZ = robustMin + static_cast<float>(heightRatio) * (robustMax - robustMin);

        Cloud pa;
        Cloud aux;
        Cloud curveCloud;
        Cloud stage1;
        std::vector<float> sectionZs;

        log << "original=" << originalPath << "\n";
        log << "original_points=" << original->size() << "\n";
        log << "z_min_max=(" << originalStats.minZ << "," << originalStats.maxZ << ")\n";
        log << "z_p01_p99=(" << robustMin << "," << robustMax << ")\n";
        log << "target_slice_z=" << targetSliceZ << " height_ratio=" << heightRatio << "\n";
        log << "slice_half=" << sliceHalf << " aux_per_leg=" << auxPerLeg << "\n\n";

        for (int i = 0; i < 4; ++i) {
            const fs::path legPath = findLegPath(partsDir, stem, i);
            if (legPath.empty()) {
                log << "leg" << i << ": missing\n";
                continue;
            }
            auto leg = loadCloud(legPath);
            auto legZ = zValues(*leg);
            if (legZ.empty()) {
                log << "leg" << i << ": empty\n";
                continue;
            }
            const float legQ75 = percentile(legZ, 0.75);
            const float legQ90 = percentile(legZ, 0.90);
            const float legQ98 = percentile(legZ, 0.98);
            float sectionZ = std::min(targetSliceZ, legQ90);
            sectionZ = std::max(sectionZ, legQ75);

            auto section = selectSection(*leg, sectionZ, sliceHalf);
            if (section.size() < 80) {
                section = upperFallbackSection(*leg, legQ75);
                sectionZ = legQ90;
            }
            sectionZs.push_back(sectionZ);

            for (const auto& p : *leg) {
                if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)
                    && p.z <= legQ98 + sliceHalf * 0.5f) {
                    pa.push_back(p);
                    stage1.push_back(p);
                }
            }
            const float legQ05 = percentile(legZ, 0.05);
            appendAuxiliaryNurbsTube(aux, curveCloud, *leg, section, legQ05, sectionZ, sliceHalf, auxPerLeg, i, log);

            log << "leg" << i << ": path=" << legPath << " points=" << leg->size()
                << " q75=" << legQ75 << " q90=" << legQ90 << " q98=" << legQ98
                << " pa_added_until=" << legQ98 + sliceHalf * 0.5f << "\n\n";
        }

        stage1 += aux;
        pa.width = static_cast<std::uint32_t>(pa.size());
        pa.height = 1;
        pa.is_dense = false;
        aux.width = static_cast<std::uint32_t>(aux.size());
        aux.height = 1;
        aux.is_dense = false;
        curveCloud.width = static_cast<std::uint32_t>(curveCloud.size());
        curveCloud.height = 1;
        curveCloud.is_dense = false;
        stage1.width = static_cast<std::uint32_t>(stage1.size());
        stage1.height = 1;
        stage1.is_dense = false;

        saveCloud(outputDir / "stage1_leg_below.pcd", pa);
        saveCloud(outputDir / "stage1_aux_points.pcd", aux);
        saveCloud(outputDir / "stage1_nurbs_curve_points.pcd", curveCloud);
        saveCloud(outputDir / "stage1_leg_below_plus_aux.pcd", stage1);

        log << "pa_points=" << pa.size() << "\n";
        log << "aux_points=" << aux.size() << "\n";
        log << "nurbs_curve_points=" << curveCloud.size() << "\n";
        log << "stage1_points=" << stage1.size() << "\n";
        std::cout << "stage1_leg_below: " << pa.size() << "\n";
        std::cout << "stage1_aux_points: " << aux.size() << "\n";
        std::cout << "stage1_nurbs_curve_points: " << curveCloud.size() << "\n";
        std::cout << "stage1_leg_below_plus_aux: " << stage1.size() << "\n";
        std::cout << "output_dir: " << outputDir << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}
