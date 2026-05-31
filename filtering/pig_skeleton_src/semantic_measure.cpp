#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    Vec3() = default;
    Vec3(double xx, double yy, double zz) : x(xx), y(yy), z(zz) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
};

struct Point {
    Vec3 p;
    std::string extra;
};

struct Options {
    fs::path input = R"(E:\PTv3_300_4leg_4ear)";
    fs::path alignedOutput = R"(E:\PTv3_300_4leg_4ear_semantic_pca_aligned)";
    fs::path measureOutput = R"(E:\PTv3_300_4leg_4ear_semantic_body_measure)";
    std::optional<fs::path> skeletonRoot;
    int bins = 96;
    int curveSamples = 180;
};

struct Frame2D {
    Vec3 origin;
    Vec3 u{1.0, 0.0, 0.0};
    Vec3 v{0.0, 1.0, 0.0};
    double zFloor = 0.0;
};

struct SampleData {
    std::string id;
    fs::path fullFile;
    std::vector<Point> full;
    std::map<std::string, std::vector<Point>> parts;
};

struct MeasureResult {
    std::string id;
    double bodyLength = 0.0;
    double chordLength = 0.0;
    std::vector<Vec3> ridgeTailToHead;
    std::vector<Vec3> curveTailToHead;
    std::vector<Vec3> keypointsHeadToTail;
};

static void printUsage() {
    std::cout
        << "Usage: pig_semantic_measure [options]\n"
        << "  --input <dir>             Original dataset root with Annotations folders\n"
        << "  --aligned-output <dir>    Output PCA-aligned full and part clouds\n"
        << "  --measure-output <dir>    Output semantic body length measurements\n"
        << "  --skeleton-root <dir>     Optional curve skeletons in the aligned coordinate frame\n"
        << "  --bins <n>                Trunk X slices, default 96\n";
}

static Options parseArgs(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needValue = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            printUsage();
            std::exit(0);
        } else if (arg == "--input") {
            opt.input = needValue(arg);
        } else if (arg == "--aligned-output") {
            opt.alignedOutput = needValue(arg);
        } else if (arg == "--measure-output") {
            opt.measureOutput = needValue(arg);
        } else if (arg == "--skeleton-root") {
            opt.skeletonRoot = fs::path(needValue(arg));
        } else if (arg == "--bins") {
            opt.bins = std::stoi(needValue(arg));
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    opt.bins = std::clamp(opt.bins, 40, 180);
    return opt;
}

static double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static double distance3(const Vec3& a, const Vec3& b) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    const double dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

static double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    q = std::clamp(q, 0.0, 1.0);
    const double pos = q * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(lo), values.end());
    const double vlo = values[lo];
    if (hi == lo) return vlo;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(hi), values.end());
    return vlo + (values[hi] - vlo) * (pos - static_cast<double>(lo));
}

static Vec3 centroid(const std::vector<Point>& points) {
    Vec3 c;
    for (const auto& p : points) c = c + p.p;
    return points.empty() ? c : c / static_cast<double>(points.size());
}

static std::vector<Point> loadCloud(const fs::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("Cannot open input file: " + file.string());
    std::vector<Point> points;
    points.reserve(70000);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        double x = 0.0, y = 0.0, z = 0.0;
        if (!(iss >> x >> y >> z)) continue;
        std::string rest;
        std::getline(iss, rest);
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            points.push_back({{x, y, z}, rest});
        }
    }
    return points;
}

static std::vector<Vec3> loadVec3Cloud(const fs::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("Cannot open input file: " + file.string());
    std::vector<Vec3> points;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        double x = 0.0, y = 0.0, z = 0.0;
        if (iss >> x >> y >> z) points.push_back({x, y, z});
    }
    return points;
}

static void writeCloud(const fs::path& file, const std::vector<Point>& points) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << std::fixed << std::setprecision(8);
    for (const auto& p : points) {
        out << p.p.x << ' ' << p.p.y << ' ' << p.p.z << p.extra << '\n';
    }
}

static std::string partLabelFromFilename(const fs::path& file) {
    std::string stem = file.stem().string();
    const auto pos = stem.rfind('_');
    if (pos != std::string::npos) stem = stem.substr(0, pos);
    return stem;
}

static SampleData loadSample(const fs::path& sampleDir) {
    const std::string id = sampleDir.filename().string();
    SampleData s;
    s.id = id;
    s.fullFile = sampleDir / (id + ".txt");
    s.full = loadCloud(s.fullFile);
    const fs::path ann = sampleDir / "Annotations";
    if (!fs::exists(ann)) throw std::runtime_error("Missing Annotations: " + ann.string());
    for (const auto& entry : fs::directory_iterator(ann)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".txt") continue;
        const std::string label = partLabelFromFilename(entry.path());
        s.parts[label] = loadCloud(entry.path());
    }
    return s;
}

static std::vector<fs::path> collectSampleDirs(const fs::path& root) {
    std::vector<fs::path> dirs;
    for (const auto& entry : fs::directory_iterator(root)) {
        if (!entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        if (!std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) continue;
        if (fs::exists(entry.path() / (name + ".txt"))) dirs.push_back(entry.path());
    }
    std::sort(dirs.begin(), dirs.end(), [](const fs::path& a, const fs::path& b) {
        return std::stoi(a.filename().string()) < std::stoi(b.filename().string());
    });
    return dirs;
}

static Frame2D computePcaFrame(const std::vector<Point>& points) {
    if (points.empty()) throw std::runtime_error("Cannot PCA empty cloud.");
    const Vec3 c = centroid(points);
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    std::vector<double> zs;
    zs.reserve(points.size());
    for (const auto& p : points) {
        const double dx = p.p.x - c.x;
        const double dy = p.p.y - c.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
        zs.push_back(p.p.z);
    }
    double ux = 1.0, uy = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double nx = cxx * ux + cxy * uy;
        const double ny = cxy * ux + cyy * uy;
        const double n = std::hypot(nx, ny);
        if (n < 1e-12) break;
        ux = nx / n;
        uy = ny / n;
    }
    return {c, {ux, uy, 0.0}, {-uy, ux, 0.0}, percentile(zs, 0.01)};
}

static Point transformPoint(const Point& p, const Frame2D& f) {
    const Vec3 d = p.p - f.origin;
    return {{dot(d, f.u), dot(d, f.v), p.p.z - f.zFloor}, p.extra};
}

static void transformCloudInPlace(std::vector<Point>& points, const Frame2D& f) {
    for (auto& p : points) p = transformPoint(p, f);
}

static std::vector<Point> mergedParts(const std::map<std::string, std::vector<Point>>& parts,
                                      const std::vector<std::string>& labels) {
    std::vector<Point> out;
    for (const auto& label : labels) {
        const auto it = parts.find(label);
        if (it == parts.end()) continue;
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    return out;
}

static std::vector<double> xsOf(const std::vector<Point>& points) {
    std::vector<double> xs;
    xs.reserve(points.size());
    for (const auto& p : points) xs.push_back(p.p.x);
    return xs;
}

static void flipXy(std::vector<Point>& points) {
    for (auto& p : points) {
        p.p.x = -p.p.x;
        p.p.y = -p.p.y;
    }
}

static void makeHeadPositiveX(SampleData& s) {
    const auto head = mergedParts(s.parts, {"head", "leftear", "rightear"});
    const auto rear = mergedParts(s.parts, {"ass", "tail"});
    if (!head.empty() && !rear.empty()) {
        if (percentile(xsOf(head), 0.50) < percentile(xsOf(rear), 0.50)) {
            flipXy(s.full);
            for (auto& kv : s.parts) flipXy(kv.second);
        }
        return;
    }
    if (!head.empty() && percentile(xsOf(head), 0.50) < 0.0) {
        flipXy(s.full);
        for (auto& kv : s.parts) flipXy(kv.second);
    }
}

static void applyTwoStagePca(SampleData& s) {
    const Frame2D fullFrame = computePcaFrame(s.full);
    transformCloudInPlace(s.full, fullFrame);
    for (auto& kv : s.parts) transformCloudInPlace(kv.second, fullFrame);
    makeHeadPositiveX(s);

    const auto semantic = mergedParts(s.parts, {
        "ass", "frontpart", "middlepart", "head", "leftear", "rightear",
        "tail", "leftbehindleg", "rightbehindleg", "leftleg", "rightleg"
    });
    const Frame2D semanticFrame = computePcaFrame(semantic.empty() ? s.full : semantic);
    transformCloudInPlace(s.full, semanticFrame);
    for (auto& kv : s.parts) transformCloudInPlace(kv.second, semanticFrame);
    makeHeadPositiveX(s);
}

static Vec3 robustCenter(const std::vector<Point>& points, double xQ0, double xQ1) {
    if (points.empty()) return {};
    const auto xs = xsOf(points);
    const double lo = percentile(xs, xQ0);
    const double hi = percentile(xs, xQ1);
    std::vector<double> vx, vy, vz;
    for (const auto& p : points) {
        if (p.p.x >= lo && p.p.x <= hi) {
            vx.push_back(p.p.x);
            vy.push_back(p.p.y);
            vz.push_back(p.p.z);
        }
    }
    if (vx.empty()) {
        for (const auto& p : points) {
            vx.push_back(p.p.x);
            vy.push_back(p.p.y);
            vz.push_back(p.p.z);
        }
    }
    return {percentile(vx, 0.50), percentile(vy, 0.50), percentile(vz, 0.50)};
}

static Vec3 allPointCenter(const std::vector<Point>& points) {
    std::vector<double> xs, ys, zs;
    for (const auto& p : points) {
        xs.push_back(p.p.x);
        ys.push_back(p.p.y);
        zs.push_back(p.p.z);
    }
    if (xs.empty()) return {};
    return {percentile(xs, 0.50), percentile(ys, 0.50), percentile(zs, 0.50)};
}

static Vec3 partPcaEndpointNearAnchor(const std::vector<Point>& part, const Vec3& anchor) {
    if (part.empty()) return {};
    if (part.size() < 8) return allPointCenter(part);
    const Vec3 c = centroid(part);
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto& p : part) {
        const double dx = p.p.x - c.x;
        const double dy = p.p.y - c.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    double ux = 1.0, uy = 0.0;
    for (int i = 0; i < 24; ++i) {
        const double nx = cxx * ux + cxy * uy;
        const double ny = cxy * ux + cyy * uy;
        const double n = std::hypot(nx, ny);
        if (n < 1e-12) break;
        ux = nx / n;
        uy = ny / n;
    }
    std::vector<double> proj;
    proj.reserve(part.size());
    const double anchorProj = (anchor.x - c.x) * ux + (anchor.y - c.y) * uy;
    for (const auto& p : part) proj.push_back((p.p.x - c.x) * ux + (p.p.y - c.y) * uy);
    const double qLo = percentile(proj, 0.08);
    const double qHi = percentile(proj, 0.92);
    const double target = std::abs(qLo - anchorProj) <= std::abs(qHi - anchorProj) ? qLo : qHi;
    const double span = std::max(std::abs(qHi - qLo), 1e-9);

    std::vector<double> xs, ys, zs;
    for (std::size_t i = 0; i < part.size(); ++i) {
        if (std::abs(proj[i] - target) <= span * 0.18) {
            xs.push_back(part[i].p.x);
            ys.push_back(part[i].p.y);
            zs.push_back(part[i].p.z);
        }
    }
    if (xs.empty()) return allPointCenter(part);
    return {percentile(xs, 0.50), percentile(ys, 0.50), percentile(zs, 0.50)};
}

static Vec3 earRootPoint(const std::map<std::string, std::vector<Point>>& parts) {
    std::vector<Vec3> roots;
    Vec3 anchor = allPointCenter(mergedParts(parts, {"head", "frontpart"}));
    for (const auto& label : {"leftear", "rightear"}) {
        const auto it = parts.find(label);
        if (it == parts.end() || it->second.empty()) continue;
        roots.push_back(partPcaEndpointNearAnchor(it->second, anchor));
    }
    if (!roots.empty()) {
        Vec3 c;
        for (const auto& p : roots) c = c + p;
        return c / static_cast<double>(roots.size());
    }
    const auto head = mergedParts(parts, {"head"});
    return robustCenter(head, 0.62, 0.88);
}

static Vec3 tailRootPoint(const std::map<std::string, std::vector<Point>>& parts) {
    const auto tailIt = parts.find("tail");
    if (tailIt != parts.end() && !tailIt->second.empty()) {
        const Vec3 anchor = allPointCenter(mergedParts(parts, {"ass"}));
        return partPcaEndpointNearAnchor(tailIt->second, anchor);
    }
    const auto ass = mergedParts(parts, {"ass"});
    return robustCenter(ass, 0.00, 0.15);
}

static void smooth(std::vector<Vec3>& pts, int radius) {
    if (pts.size() < 5) return;
    std::vector<Vec3> out = pts;
    const double sigma = std::max(1.0, radius * 0.55);
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const std::size_t begin = i < static_cast<std::size_t>(radius) ? 0 : i - static_cast<std::size_t>(radius);
        const std::size_t end = std::min(pts.size() - 1, i + static_cast<std::size_t>(radius));
        Vec3 acc;
        double sw = 0.0;
        for (std::size_t j = begin; j <= end; ++j) {
            const double d = static_cast<double>(j > i ? j - i : i - j);
            const double w = std::exp(-0.5 * (d / sigma) * (d / sigma));
            acc = acc + pts[j] * w;
            sw += w;
        }
        out[i] = acc / std::max(sw, 1e-9);
    }
    pts.swap(out);
}

static std::vector<Vec3> trunkDorsalRidge(const std::map<std::string, std::vector<Point>>& parts, const Options& opt) {
    const auto trunk = mergedParts(parts, {"ass", "middlepart", "frontpart"});
    if (trunk.size() < 100) throw std::runtime_error("Too few trunk points.");
    std::vector<double> xs, ys, zs;
    xs.reserve(trunk.size());
    ys.reserve(trunk.size());
    zs.reserve(trunk.size());
    for (const auto& p : trunk) {
        xs.push_back(p.p.x);
        ys.push_back(p.p.y);
        zs.push_back(p.p.z);
    }
    const double xMin = percentile(xs, 0.01);
    const double xMax = percentile(xs, 0.99);
    const double y02 = percentile(ys, 0.02);
    const double y98 = percentile(ys, 0.98);
    const double z02 = percentile(zs, 0.02);
    const double z98 = percentile(zs, 0.98);
    const double width = std::max(y98 - y02, 1e-6);
    const double height = std::max(z98 - z02, 1e-6);
    const double binW = std::max((xMax - xMin) / static_cast<double>(opt.bins), 1e-9);

    std::vector<std::vector<const Point*>> bins(static_cast<std::size_t>(opt.bins));
    for (const auto& p : trunk) {
        if (p.p.x < xMin || p.p.x > xMax) continue;
        int b = static_cast<int>((p.p.x - xMin) / binW);
        b = std::clamp(b, 0, opt.bins - 1);
        bins[static_cast<std::size_t>(b)].push_back(&p);
    }

    std::vector<Vec3> ridge;
    for (int b = 0; b < opt.bins; ++b) {
        const auto& slice = bins[static_cast<std::size_t>(b)];
        if (slice.size() < 20) continue;
        std::vector<double> sy;
        sy.reserve(slice.size());
        for (const auto* p : slice) sy.push_back(p->p.y);
        const double yMed = percentile(sy, 0.50);
        std::vector<double> dx, dy, dz;
        for (const auto* p : slice) {
            if (std::abs(p->p.y - yMed) <= width * 0.20 && p->p.z >= z02 + height * 0.38) {
                dx.push_back(p->p.x);
                dy.push_back(p->p.y);
                dz.push_back(p->p.z);
            }
        }
        if (dz.size() < 8) {
            for (const auto* p : slice) {
                if (p->p.z >= z02 + height * 0.48) {
                    dx.push_back(p->p.x);
                    dy.push_back(p->p.y);
                    dz.push_back(p->p.z);
                }
            }
        }
        if (dz.size() < 8) continue;
        ridge.push_back({percentile(dx, 0.50), percentile(dy, 0.50), percentile(dz, 0.86)});
    }
    std::sort(ridge.begin(), ridge.end(), [](const Vec3& a, const Vec3& b) { return a.x < b.x; });
    smooth(ridge, 3);
    smooth(ridge, 4);
    return ridge;
}

static Vec3 catmullRom(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, double t) {
    const double t2 = t * t;
    const double t3 = t2 * t;
    return (p1 * 2.0
        + (p2 - p0) * t
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
        + (p3 - p0 + (p1 - p2) * 3.0) * t3) * 0.5;
}

static std::vector<Vec3> resampleByArc(const std::vector<Vec3>& points, int count) {
    if (points.empty() || count <= 0) return {};
    if (points.size() == 1) return std::vector<Vec3>(static_cast<std::size_t>(count), points.front());
    std::vector<double> arc(points.size(), 0.0);
    for (std::size_t i = 1; i < points.size(); ++i) arc[i] = arc[i - 1] + distance3(points[i - 1], points[i]);
    const double total = std::max(arc.back(), 1e-9);
    std::vector<Vec3> out;
    out.reserve(static_cast<std::size_t>(count));
    std::size_t j = 1;
    for (int i = 0; i < count; ++i) {
        const double target = total * (count == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(count - 1));
        while (j + 1 < arc.size() && arc[j] < target) ++j;
        const double a = std::clamp((target - arc[j - 1]) / std::max(arc[j] - arc[j - 1], 1e-9), 0.0, 1.0);
        out.push_back(points[j - 1] * (1.0 - a) + points[j] * a);
    }
    return out;
}

static std::vector<Vec3> catmullDense(const std::vector<Vec3>& keys, int samples) {
    if (keys.size() < 2) return keys;
    std::vector<Vec3> dense;
    const int segments = static_cast<int>(keys.size()) - 1;
    for (int i = 0; i < samples; ++i) {
        const double u = (samples == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(samples - 1)) * segments;
        const int seg = std::min(static_cast<int>(std::floor(u)), segments - 1);
        const double t = u - static_cast<double>(seg);
        const Vec3& p0 = keys[static_cast<std::size_t>(std::max(seg - 1, 0))];
        const Vec3& p1 = keys[static_cast<std::size_t>(seg)];
        const Vec3& p2 = keys[static_cast<std::size_t>(seg + 1)];
        const Vec3& p3 = keys[static_cast<std::size_t>(std::min(seg + 2, segments))];
        dense.push_back(catmullRom(p0, p1, p2, p3, t));
    }
    return dense;
}

static double polylineLength(const std::vector<Vec3>& pts) {
    double len = 0.0;
    for (std::size_t i = 1; i < pts.size(); ++i) len += distance3(pts[i - 1], pts[i]);
    return len;
}

static int inferTrunkCount(const std::vector<Vec3>& skeleton) {
    if (skeleton.size() < 20) return static_cast<int>(skeleton.size());
    std::vector<double> steps;
    for (std::size_t i = 1; i < skeleton.size(); ++i) steps.push_back(distance3(skeleton[i - 1], skeleton[i]));
    std::vector<double> headSteps(steps.begin(), steps.begin() + std::min<std::size_t>(steps.size(), 35));
    const double medStep = percentile(headSteps, 0.50);
    std::vector<double> zs;
    for (const auto& p : skeleton) zs.push_back(p.z);
    for (std::size_t i = 18; i + 1 < skeleton.size(); ++i) {
        if (steps[i] > std::max(medStep * 3.0, 0.10)) return static_cast<int>(i + 1);
        std::vector<double> prefixZ(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(i + 1));
        if (skeleton[i + 1].z < percentile(prefixZ, 0.25) - 0.05 && steps[i] > std::max(medStep * 1.8, 0.06)) {
            return static_cast<int>(i + 1);
        }
    }
    const double zCut = percentile(zs, 0.45);
    for (std::size_t i = 20; i < skeleton.size(); ++i) {
        if (skeleton[i].z < zCut) return static_cast<int>(i);
    }
    return static_cast<int>(skeleton.size());
}

static Vec3 pointAtXOnCurve(const std::vector<Vec3>& curve, double x) {
    if (curve.empty()) return {};
    if (curve.size() == 1) return curve.front();
    std::vector<Vec3> sorted = curve;
    std::sort(sorted.begin(), sorted.end(), [](const Vec3& a, const Vec3& b) { return a.x < b.x; });
    if (x <= sorted.front().x) return {x, sorted.front().y, sorted.front().z};
    if (x >= sorted.back().x) return {x, sorted.back().y, sorted.back().z};
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i].x < x) continue;
        const double a = std::clamp((x - sorted[i - 1].x) / std::max(sorted[i].x - sorted[i - 1].x, 1e-9), 0.0, 1.0);
        const Vec3 p = sorted[i - 1] * (1.0 - a) + sorted[i] * a;
        return {x, p.y, p.z};
    }
    return {x, sorted.back().y, sorted.back().z};
}

static std::vector<Vec3> skeletonSegmentBetweenX(const std::vector<Vec3>& skeleton, double x0, double x1) {
    const int trunkN = inferTrunkCount(skeleton);
    std::vector<Vec3> trunk(skeleton.begin(), skeleton.begin() + std::min<int>(trunkN, static_cast<int>(skeleton.size())));
    if (trunk.size() < 4) return {};
    std::sort(trunk.begin(), trunk.end(), [](const Vec3& a, const Vec3& b) { return a.x < b.x; });
    const double lo = std::min(x0, x1);
    const double hi = std::max(x0, x1);
    std::vector<Vec3> segment;
    segment.push_back(pointAtXOnCurve(trunk, lo));
    for (const auto& p : trunk) {
        if (p.x > lo && p.x < hi) segment.push_back(p);
    }
    segment.push_back(pointAtXOnCurve(trunk, hi));
    smooth(segment, 2);
    return segment;
}

static Vec3 skeletonReferenceDirection(const std::vector<Vec3>* skeleton) {
    if (skeleton == nullptr || skeleton->size() < 4) return {1.0, 0.0, 0.0};
    const int trunkN = inferTrunkCount(*skeleton);
    std::vector<Vec3> trunk(skeleton->begin(), skeleton->begin() + std::min<int>(trunkN, static_cast<int>(skeleton->size())));
    if (trunk.size() < 4) return {1.0, 0.0, 0.0};
    std::sort(trunk.begin(), trunk.end(), [](const Vec3& a, const Vec3& b) { return a.x < b.x; });
    Vec3 d = trunk.back() - trunk.front();
    d.z = 0.0;
    const double n = std::hypot(d.x, d.y);
    if (n < 1e-9) return {1.0, 0.0, 0.0};
    return {d.x / n, d.y / n, 0.0};
}

static Vec3 partPcaAxisAlignedToReference(const std::vector<Point>& part, const Vec3& referenceDir) {
    if (part.size() < 8) return referenceDir.x == 0.0 && referenceDir.y == 0.0 ? Vec3{1.0, 0.0, 0.0} : referenceDir;
    const Vec3 c = centroid(part);
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto& p : part) {
        const double dx = p.p.x - c.x;
        const double dy = p.p.y - c.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    double ux = 1.0;
    double uy = 0.0;
    for (int i = 0; i < 24; ++i) {
        const double nx = cxx * ux + cxy * uy;
        const double ny = cxy * ux + cyy * uy;
        const double n = std::hypot(nx, ny);
        if (n < 1e-12) break;
        ux = nx / n;
        uy = ny / n;
    }
    double vx = -uy;
    double vy = ux;
    if (std::abs(vx * referenceDir.x + vy * referenceDir.y) > std::abs(ux * referenceDir.x + uy * referenceDir.y)) {
        ux = vx;
        uy = vy;
    }
    if (ux * referenceDir.x + uy * referenceDir.y < 0.0) {
        ux = -ux;
        uy = -uy;
    }
    return {ux, uy, 0.0};
}

static Vec3 semanticPartEndpoint(const std::vector<Point>& part, const Vec3& referenceDir, bool highEnd, bool dorsalPoint) {
    if (part.empty()) return {};
    const Vec3 c = centroid(part);
    const Vec3 u = partPcaAxisAlignedToReference(part, referenceDir);
    std::vector<double> proj;
    proj.reserve(part.size());
    for (const auto& p : part) {
        proj.push_back((p.p.x - c.x) * u.x + (p.p.y - c.y) * u.y);
    }
    const double qLo = percentile(proj, 0.08);
    const double qHi = percentile(proj, 0.92);
    const double target = highEnd ? qHi : qLo;
    const double span = std::max(std::abs(qHi - qLo), 1e-9);

    std::vector<double> sx, sy, sz;
    for (std::size_t i = 0; i < part.size(); ++i) {
        if (std::abs(proj[i] - target) <= span * 0.13) {
            sx.push_back(part[i].p.x);
            sy.push_back(part[i].p.y);
            sz.push_back(part[i].p.z);
        }
    }
    if (sx.empty()) return allPointCenter(part);

    if (dorsalPoint && sz.size() >= 8) {
        const double zCut = percentile(sz, 0.58);
        std::vector<double> tx, ty, tz;
        for (std::size_t i = 0; i < sx.size(); ++i) {
            if (sz[i] >= zCut) {
                tx.push_back(sx[i]);
                ty.push_back(sy[i]);
                tz.push_back(sz[i]);
            }
        }
        if (tx.size() >= 4) {
            sx.swap(tx);
            sy.swap(ty);
            sz.swap(tz);
        }
    }

    return {
        percentile(sx, 0.50),
        (percentile(sy, 0.08) + percentile(sy, 0.92)) * 0.5,
        dorsalPoint ? percentile(sz, 0.82) : percentile(sz, 0.50)
    };
}

static Vec3 globalXEndpoint(const std::vector<Point>& part, bool highEnd, bool dorsalPoint) {
    if (part.empty()) return {};
    std::vector<double> xs;
    xs.reserve(part.size());
    for (const auto& p : part) xs.push_back(p.p.x);
    const double xLo = percentile(xs, 0.08);
    const double xHi = percentile(xs, 0.92);
    const double target = highEnd ? xHi : xLo;
    const double span = std::max(std::abs(xHi - xLo), 1e-9);
    std::vector<double> sx, sy, sz;
    for (const auto& p : part) {
        if (std::abs(p.p.x - target) <= span * 0.15) {
            sx.push_back(p.p.x);
            sy.push_back(p.p.y);
            sz.push_back(p.p.z);
        }
    }
    if (sx.empty()) return allPointCenter(part);
    if (dorsalPoint && sz.size() >= 8) {
        const double zCut = percentile(sz, 0.58);
        std::vector<double> tx, ty, tz;
        for (std::size_t i = 0; i < sx.size(); ++i) {
            if (sz[i] >= zCut) {
                tx.push_back(sx[i]);
                ty.push_back(sy[i]);
                tz.push_back(sz[i]);
            }
        }
        if (tx.size() >= 4) {
            sx.swap(tx);
            sy.swap(ty);
            sz.swap(tz);
        }
    }
    return {
        percentile(sx, 0.50),
        (percentile(sy, 0.08) + percentile(sy, 0.92)) * 0.5,
        dorsalPoint ? percentile(sz, 0.82) : percentile(sz, 0.50)
    };
}

static Vec3 paperXBackEndpoint(const std::vector<Point>& part, bool highEnd, bool dorsalPoint) {
    if (part.empty()) return {};
    std::vector<double> allX, allY, allZ;
    allX.reserve(part.size());
    allY.reserve(part.size());
    allZ.reserve(part.size());
    for (const auto& p : part) {
        allX.push_back(p.p.x);
        allY.push_back(p.p.y);
        allZ.push_back(p.p.z);
    }

    const double xLo = percentile(allX, 0.06);
    const double xHi = percentile(allX, 0.94);
    const double target = highEnd ? xHi : xLo;
    const double span = std::max(xHi - xLo, 1e-9);
    double halfWindow = span * 0.12;

    std::vector<double> sx, sy, sz;
    for (int attempt = 0; attempt < 3; ++attempt) {
        sx.clear();
        sy.clear();
        sz.clear();
        for (const auto& p : part) {
            if (std::abs(p.p.x - target) <= halfWindow) {
                sx.push_back(p.p.x);
                sy.push_back(p.p.y);
                sz.push_back(p.p.z);
            }
        }
        if (sx.size() >= 16 || halfWindow >= span * 0.28) break;
        halfWindow *= 1.45;
    }
    if (sx.empty()) return allPointCenter(part);

    if (dorsalPoint && sz.size() >= 12) {
        const double zCut = percentile(sz, 0.62);
        std::vector<double> tx, ty, tz;
        for (std::size_t i = 0; i < sx.size(); ++i) {
            if (sz[i] >= zCut) {
                tx.push_back(sx[i]);
                ty.push_back(sy[i]);
                tz.push_back(sz[i]);
            }
        }
        if (tx.size() >= 6) {
            sx.swap(tx);
            sy.swap(ty);
            sz.swap(tz);
        }
    }

    return {
        percentile(sx, highEnd ? 0.62 : 0.38),
        (percentile(sy, 0.06) + percentile(sy, 0.94)) * 0.5,
        dorsalPoint ? percentile(sz, 0.86) : percentile(sz, 0.50)
    };
}

static Vec3 minGlobalXPoint(const std::vector<Point>& part) {
    if (part.empty()) return {};
    return std::min_element(part.begin(), part.end(), [](const Point& a, const Point& b) {
        return a.p.x < b.p.x;
    })->p;
}

static Vec3 pcaSliceHighestZPoint(const std::vector<Point>& part, double axisFraction) {
    if (part.empty()) return {};
    const Vec3 c = centroid(part);
    const Vec3 u = partPcaAxisAlignedToReference(part, {1.0, 0.0, 0.0});
    const Vec3 v{-u.y, u.x, 0.0};

    std::vector<double> px;
    px.reserve(part.size());
    for (const auto& p : part) {
        px.push_back((p.p.x - c.x) * u.x + (p.p.y - c.y) * u.y);
    }
    const double xLo = percentile(px, 0.06);
    const double xHi = percentile(px, 0.94);
    const double target = xLo + (xHi - xLo) * std::clamp(axisFraction, 0.0, 1.0);
    const double span = std::max(xHi - xLo, 1e-9);
    double halfWindow = span * 0.08;

    std::vector<std::size_t> selected;
    for (int attempt = 0; attempt < 3; ++attempt) {
        selected.clear();
        for (std::size_t i = 0; i < part.size(); ++i) {
            if (std::abs(px[i] - target) > halfWindow) continue;
            selected.push_back(i);
        }
        if (selected.size() >= 12 || halfWindow >= span * 0.24) break;
        halfWindow *= 1.45;
    }
    if (selected.empty()) return allPointCenter(part);

    std::size_t best = selected.front();
    double bestZ = part[best].p.z;
    double bestCenterDist = std::numeric_limits<double>::max();
    std::vector<double> localY;
    localY.reserve(selected.size());
    for (const auto idx : selected) {
        localY.push_back((part[idx].p.x - c.x) * v.x + (part[idx].p.y - c.y) * v.y);
    }
    const double yCenter = (percentile(localY, 0.06) + percentile(localY, 0.94)) * 0.5;
    for (const auto idx : selected) {
        const double ly = (part[idx].p.x - c.x) * v.x + (part[idx].p.y - c.y) * v.y;
        const double centerDist = std::abs(ly - yCenter);
        if (part[idx].p.z > bestZ || (std::abs(part[idx].p.z - bestZ) < 1e-9 && centerDist < bestCenterDist)) {
            best = idx;
            bestZ = part[idx].p.z;
            bestCenterDist = centerDist;
        }
    }
    return part[best].p;
}

static double nearestDistanceSquaredToPart(const Vec3& p, const std::vector<Point>& part) {
    double best = std::numeric_limits<double>::max();
    for (const auto& q : part) {
        const double dx = p.x - q.p.x;
        const double dy = p.y - q.p.y;
        const double dz = p.z - q.p.z;
        best = std::min(best, dx * dx + dy * dy + dz * dz);
    }
    return best;
}

static Vec3 tailMaxNearAssPoint(const std::vector<Point>& ass, const std::vector<Point>& tail) {
    if (tail.empty()) return ass.empty() ? Vec3{} : allPointCenter(ass);
    if (ass.empty()) return minGlobalXPoint(tail);

    std::vector<Point> combined = ass;
    combined.insert(combined.end(), tail.begin(), tail.end());
    const Vec3 c = centroid(combined);
    Vec3 u = partPcaAxisAlignedToReference(combined, {1.0, 0.0, 0.0});

    auto projections = [&](const std::vector<Point>& pts) {
        std::vector<double> out;
        out.reserve(pts.size());
        for (const auto& p : pts) out.push_back((p.p.x - c.x) * u.x + (p.p.y - c.y) * u.y);
        return out;
    };

    auto assProj = projections(ass);
    auto tailProj = projections(tail);
    if (percentile(tailProj, 0.50) < percentile(assProj, 0.50)) {
        u = u * -1.0;
        assProj = projections(ass);
        tailProj = projections(tail);
    }

    const double tHi = percentile(tailProj, 0.98);
    const double tLo = percentile(tailProj, 0.02);
    const double span = std::max(tHi - tLo, 1e-9);
    double minProj = tHi - span * 0.06;
    std::vector<std::size_t> selected;
    for (int attempt = 0; attempt < 3; ++attempt) {
        selected.clear();
        for (std::size_t i = 0; i < tail.size(); ++i) {
            if (tailProj[i] >= minProj) selected.push_back(i);
        }
        if (!selected.empty()) break;
        minProj -= span * 0.04;
    }
    if (selected.empty()) {
        const auto it = std::max_element(tailProj.begin(), tailProj.end());
        selected.push_back(static_cast<std::size_t>(std::distance(tailProj.begin(), it)));
    }

    std::size_t best = selected.front();
    double bestDist = nearestDistanceSquaredToPart(tail[best].p, ass);
    double bestProj = tailProj[best];
    for (const auto idx : selected) {
        const double d = nearestDistanceSquaredToPart(tail[idx].p, ass);
        if (d < bestDist || (std::abs(d - bestDist) < 1e-12 && tailProj[idx] > bestProj)) {
            best = idx;
            bestDist = d;
            bestProj = tailProj[idx];
        }
    }
    return tail[best].p;
}

static Vec3 semanticEarRootPoint(const std::map<std::string, std::vector<Point>>& parts) {
    std::vector<Vec3> roots;
    for (const auto& label : {"leftear", "rightear"}) {
        const auto it = parts.find(label);
        if (it == parts.end() || it->second.empty()) continue;
        roots.push_back(minGlobalXPoint(it->second));
    }
    if (!roots.empty()) {
        Vec3 c;
        for (const auto& p : roots) c = c + p;
        return c / static_cast<double>(roots.size());
    }
    const auto head = mergedParts(parts, {"head"});
    return pcaSliceHighestZPoint(head, 1.0);
}

static std::vector<Vec3> paperBodyLengthKeypoints(const SampleData& s, const std::vector<Vec3>* skeleton) {
    (void)skeleton;
    const auto front = mergedParts(s.parts, {"frontpart"});
    const auto middle = mergedParts(s.parts, {"middlepart"});
    const auto rear = mergedParts(s.parts, {"ass"});
    const auto tail = mergedParts(s.parts, {"tail"});
    if (front.empty() || middle.empty() || rear.empty()) {
        throw std::runtime_error("Missing trunk semantic parts for B2-B7.");
    }

    std::vector<Vec3> b;
    b.reserve(8);
    b.push_back(semanticEarRootPoint(s.parts));       // B1: midpoint of left/right ear minimum-X points.
    b.push_back(pcaSliceHighestZPoint(front, 1.0));   // B2: frontpart PCA X-maximum slice, highest Z.
    b.push_back(pcaSliceHighestZPoint(front, 0.5));   // B3: frontpart PCA X-middle slice, highest Z.
    b.push_back(pcaSliceHighestZPoint(middle, 1.0));  // B4: middlepart PCA X-maximum slice, highest Z.
    b.push_back(pcaSliceHighestZPoint(middle, 0.5));  // B5: middlepart PCA X-middle slice, highest Z.
    b.push_back(pcaSliceHighestZPoint(rear, 1.0));    // B6: ass PCA X-maximum slice, highest Z.
    b.push_back(pcaSliceHighestZPoint(rear, 0.5));    // B7: ass PCA X-middle slice, highest Z.
    if (!tail.empty()) {
        b.push_back(tailMaxNearAssPoint(rear, tail)); // B8: ass+tail PCA, tail X-maximum near ass.
    } else {
        b.push_back(pcaSliceHighestZPoint(rear, 0.0));
    }
    return b;
}

static MeasureResult measureSemanticBodyLength(const SampleData& s, const Options& opt, const std::vector<Vec3>* skeleton) {
    const auto keyHeadToTail = paperBodyLengthKeypoints(s, skeleton);
    std::vector<Vec3> keyTailToHead = keyHeadToTail;
    std::reverse(keyTailToHead.begin(), keyTailToHead.end());
    auto curve = catmullDense(keyTailToHead, opt.curveSamples);
    smooth(curve, 2);

    MeasureResult r;
    r.id = s.id;
    r.bodyLength = polylineLength(curve);
    r.chordLength = distance3(keyTailToHead.front(), keyTailToHead.back());
    r.ridgeTailToHead = keyTailToHead;
    r.curveTailToHead = std::move(curve);
    r.keypointsHeadToTail = keyHeadToTail;
    return r;
}

static void writeVec3File(const fs::path& file, const std::vector<Vec3>& points) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << std::fixed << std::setprecision(8);
    for (const auto& p : points) out << p.x << ' ' << p.y << ' ' << p.z << '\n';
}

static void writeKeypoints(const fs::path& file, const MeasureResult& r) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << "label x y z\n" << std::fixed << std::setprecision(8);
    for (std::size_t i = 0; i < r.keypointsHeadToTail.size(); ++i) {
        out << 'B' << (i + 1) << ' ' << r.keypointsHeadToTail[i].x << ' '
            << r.keypointsHeadToTail[i].y << ' ' << r.keypointsHeadToTail[i].z << '\n';
    }
}

static std::array<std::string, 8> keypointPartLabels() {
    return {
        "leftear+rightear",
        "frontpart",
        "frontpart",
        "middlepart",
        "middlepart",
        "ass",
        "ass",
        "tail"
    };
}

static std::array<std::string, 8> keypointRules() {
    return {
        "Left/right ear minimum global-X points midpoint",
        "Frontpart PCA X-maximum slice, highest Z point",
        "Frontpart PCA X-middle slice, highest Z point",
        "Middlepart PCA X-maximum slice, highest Z point",
        "Middlepart PCA X-middle slice, highest Z point",
        "Ass PCA X-maximum slice, highest Z point",
        "Ass PCA X-middle slice, highest Z point",
        "Ass+tail PCA axis, tail X-maximum candidate closest to ass"
    };
}

static std::array<int, 3> partColor(const std::string& label) {
    if (label == "head") return {245, 170, 55};
    if (label == "frontpart") return {45, 150, 230};
    if (label == "middlepart") return {55, 190, 105};
    if (label == "ass") return {230, 95, 80};
    if (label == "tail") return {170, 80, 210};
    if (label == "leftear" || label == "rightear") return {250, 210, 45};
    if (label.find("leg") != std::string::npos) return {150, 150, 150};
    return {110, 110, 110};
}

static std::array<int, 3> keypointColor(std::size_t i) {
    static const std::array<std::array<int, 3>, 8> colors{{
        {{255, 0, 255}}, {{255, 0, 0}}, {{255, 90, 0}}, {{255, 180, 0}},
        {{0, 200, 255}}, {{0, 90, 255}}, {{120, 0, 255}}, {{0, 0, 0}}
    }};
    return colors[std::min<std::size_t>(i, colors.size() - 1)];
}

static double markerRadius(const SampleData& s) {
    if (s.full.empty()) return 0.012;
    std::vector<double> xs, ys, zs;
    xs.reserve(s.full.size());
    ys.reserve(s.full.size());
    zs.reserve(s.full.size());
    for (const auto& p : s.full) {
        xs.push_back(p.p.x);
        ys.push_back(p.p.y);
        zs.push_back(p.p.z);
    }
    const double dx = percentile(xs, 0.98) - percentile(xs, 0.02);
    const double dy = percentile(ys, 0.98) - percentile(ys, 0.02);
    const double dz = percentile(zs, 0.98) - percentile(zs, 0.02);
    return std::max(std::sqrt(dx * dx + dy * dy + dz * dz) * 0.008, 0.008);
}

static void writeKeypointPartOverlay(const fs::path& file, const SampleData& s, const MeasureResult& r) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << std::fixed << std::setprecision(8);

    for (const auto& kv : s.parts) {
        const auto rgb = partColor(kv.first);
        for (const auto& p : kv.second) {
            out << p.p.x << ' ' << p.p.y << ' ' << p.p.z << ' '
                << rgb[0] << ' ' << rgb[1] << ' ' << rgb[2] << '\n';
        }
    }

    const double r0 = markerRadius(s);
    const std::array<Vec3, 7> offsets{{
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}
    }};
    for (std::size_t i = 0; i < r.keypointsHeadToTail.size(); ++i) {
        const auto rgb = keypointColor(i);
        const Vec3& p = r.keypointsHeadToTail[i];
        for (const auto& o : offsets) {
            out << p.x + o.x * r0 << ' ' << p.y + o.y * r0 << ' ' << p.z + o.z * r0 << ' '
                << rgb[0] << ' ' << rgb[1] << ' ' << rgb[2] << '\n';
        }
    }
}

static void writeKeypointPartMap(const fs::path& file, const MeasureResult& r) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    const auto parts = keypointPartLabels();
    const auto rules = keypointRules();
    out << "label,part,rule,x,y,z,r,g,b\n" << std::fixed << std::setprecision(8);
    for (std::size_t i = 0; i < r.keypointsHeadToTail.size() && i < parts.size(); ++i) {
        const auto rgb = keypointColor(i);
        const auto& p = r.keypointsHeadToTail[i];
        out << 'B' << (i + 1) << ',' << parts[i] << ",\"" << rules[i] << "\","
            << p.x << ',' << p.y << ',' << p.z << ','
            << rgb[0] << ',' << rgb[1] << ',' << rgb[2] << '\n';
    }
}

static std::vector<Point> previewPoints(const std::vector<Point>& points, int maxPoints) {
    if (static_cast<int>(points.size()) <= maxPoints) return points;
    std::vector<Point> out;
    out.reserve(static_cast<std::size_t>(maxPoints));
    const double step = static_cast<double>(points.size()) / static_cast<double>(maxPoints);
    for (int i = 0; i < maxPoints; ++i) out.push_back(points[static_cast<std::size_t>(i * step)]);
    return out;
}

static void writeSvg(const fs::path& file, const SampleData& s, const MeasureResult& r) {
    fs::create_directories(file.parent_path());
    std::vector<double> xs, zs;
    for (const auto& p : s.full) {
        xs.push_back(p.p.x);
        zs.push_back(p.p.z);
    }
    const double xmin = percentile(xs, 0.005), xmax = percentile(xs, 0.995);
    const double zmin = percentile(zs, 0.005), zmax = percentile(zs, 0.995);
    const double w = 1200.0, h = 430.0, pad = 34.0;
    auto sx = [&](double x) { return pad + (x - xmin) / std::max(xmax - xmin, 1e-9) * (w - pad * 2.0); };
    auto sy = [&](double z) { return h - pad - (z - zmin) / std::max(zmax - zmin, 1e-9) * (h - pad * 2.0); };

    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << std::fixed << std::setprecision(2);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << w << "\" height=\"" << h << "\">\n";
    out << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n";
    out << "<text x=\"18\" y=\"24\" font-family=\"Arial\" font-size=\"18\" font-weight=\"700\">Semantic sample "
        << r.id << " body length = " << std::setprecision(4) << r.bodyLength << " m</text>\n" << std::setprecision(2);
    for (const auto& p : previewPoints(s.full, 9000)) {
        out << "<circle cx=\"" << sx(p.p.x) << "\" cy=\"" << sy(p.p.z)
            << "\" r=\"0.55\" fill=\"#777\" opacity=\"0.16\"/>\n";
    }
    out << "<polyline fill=\"none\" stroke=\"#d7191c\" stroke-width=\"4\" stroke-linecap=\"round\" stroke-linejoin=\"round\" points=\"";
    for (const auto& p : r.curveTailToHead) out << sx(p.x) << ',' << sy(p.z) << ' ';
    out << "\"/>\n";
    for (std::size_t i = 0; i < r.keypointsHeadToTail.size(); ++i) {
        const auto& p = r.keypointsHeadToTail[i];
        out << "<circle cx=\"" << sx(p.x) << "\" cy=\"" << sy(p.z)
            << "\" r=\"5\" fill=\"#1565c0\" stroke=\"white\" stroke-width=\"1.5\"/>\n";
        out << "<text x=\"" << sx(p.x) + 7 << "\" y=\"" << sy(p.z) - 7
            << "\" font-family=\"Arial\" font-size=\"13\" fill=\"#1565c0\">B" << (i + 1) << "</text>\n";
    }
    out << "<text x=\"18\" y=\"" << h - 13
        << "\" font-family=\"Arial\" font-size=\"13\" fill=\"#555\">gray: full cloud, red: semantic body length curve, blue: B1-B8; +X head direction</text>\n";
    out << "</svg>\n";
}

static void writeAlignedSample(const SampleData& s, const Options& opt) {
    const fs::path base = opt.alignedOutput / s.id;
    writeCloud(base / (s.id + ".txt"), s.full);
    for (const auto& kv : s.parts) {
        writeCloud(base / "Annotations" / (kv.first + "_" + s.id + ".txt"), kv.second);
    }
}

int main(int argc, char** argv) {
    try {
        const Options opt = parseArgs(argc, argv);
        const auto dirs = collectSampleDirs(opt.input);
        if (dirs.empty()) {
            std::cerr << "No sample dirs found under " << opt.input << "\n";
            return 2;
        }

        fs::create_directories(opt.measureOutput);
        fs::create_directories(opt.alignedOutput);
        std::ofstream summary(opt.measureOutput / "semantic_body_length_measurements.csv");
        summary << "id,status,semantic_body_length_m,chord_length_m,b1_x,b1_y,b1_z,b8_x,b8_y,b8_z,error\n";

        std::cout << "Found " << dirs.size() << " semantic samples.\n";
        int ok = 0;
        for (const auto& dir : dirs) {
            const auto start = std::chrono::steady_clock::now();
            const std::string id = dir.filename().string();
            try {
                auto sample = loadSample(dir);
                applyTwoStagePca(sample);
                writeAlignedSample(sample, opt);
                std::vector<Vec3> skeleton;
                if (opt.skeletonRoot.has_value()) {
                    const fs::path skelFile = *opt.skeletonRoot / (sample.id + "_skeleton.txt");
                    if (fs::exists(skelFile)) skeleton = loadVec3Cloud(skelFile);
                }
                const auto result = measureSemanticBodyLength(sample, opt, skeleton.empty() ? nullptr : &skeleton);

                const fs::path outDir = opt.measureOutput / sample.id;
                writeKeypoints(outDir / (sample.id + "_semantic_B1_B8.txt"), result);
                writeKeypointPartOverlay(outDir / (sample.id + "_keypoints_parts_overlay.txt"), sample, result);
                writeKeypointPartMap(outDir / (sample.id + "_keypoint_part_map.csv"), result);
                writeVec3File(outDir / (sample.id + "_semantic_body_length_curve.txt"), result.curveTailToHead);
                writeVec3File(outDir / (sample.id + "_semantic_ridge_controls.txt"), result.ridgeTailToHead);
                writeSvg(outDir / (sample.id + "_semantic_body_length_side.svg"), sample, result);

                const auto& b1 = result.keypointsHeadToTail.front();
                const auto& b8 = result.keypointsHeadToTail.back();
                summary << sample.id << ",ok," << std::fixed << std::setprecision(8)
                    << result.bodyLength << ',' << result.chordLength << ','
                    << b1.x << ',' << b1.y << ',' << b1.z << ','
                    << b8.x << ',' << b8.y << ',' << b8.z << ",\n";

                const auto end = std::chrono::steady_clock::now();
                const double seconds = std::chrono::duration<double>(end - start).count();
                std::cout << "[" << (++ok) << "/" << dirs.size() << "] "
                          << sample.id << " semantic_length=" << std::fixed << std::setprecision(4)
                          << result.bodyLength << "m parts=" << sample.parts.size()
                          << " time=" << std::setprecision(2) << seconds << "s\n";
            } catch (const std::exception& e) {
                summary << id << ",error,,,,,,,,\"" << e.what() << "\"\n";
                const auto end = std::chrono::steady_clock::now();
                const double seconds = std::chrono::duration<double>(end - start).count();
                std::cout << "[" << (++ok) << "/" << dirs.size() << "] "
                          << id << " ERROR: " << e.what()
                          << " time=" << std::fixed << std::setprecision(2) << seconds << "s\n";
            }
        }
        std::cout << "Wrote aligned semantic clouds: " << opt.alignedOutput << "\n";
        std::cout << "Wrote semantic measurements: " << opt.measureOutput << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
