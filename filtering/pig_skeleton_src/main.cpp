#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3() = default;
    Vec3(double xx, double yy, double zz) : x(xx), y(yy), z(zz) {}

    Vec3 operator+(const Vec3& other) const { return {x + other.x, y + other.y, z + other.z}; }
    Vec3 operator-(const Vec3& other) const { return {x - other.x, y - other.y, z - other.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& other) {
        x += other.x;
        y += other.y;
        z += other.z;
        return *this;
    }
};

static double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static double norm2(const Vec3& v) {
    return dot(v, v);
}

static double norm(const Vec3& v) {
    return std::sqrt(norm2(v));
}

struct Bounds {
    Vec3 min;
    Vec3 max;
};

static Bounds computeBounds(const std::vector<Vec3>& points) {
    Bounds b;
    const double inf = std::numeric_limits<double>::infinity();
    b.min = {inf, inf, inf};
    b.max = {-inf, -inf, -inf};
    for (const auto& p : points) {
        b.min.x = std::min(b.min.x, p.x);
        b.min.y = std::min(b.min.y, p.y);
        b.min.z = std::min(b.min.z, p.z);
        b.max.x = std::max(b.max.x, p.x);
        b.max.y = std::max(b.max.y, p.y);
        b.max.z = std::max(b.max.z, p.z);
    }
    return b;
}

static double diagonal(const Bounds& b) {
    return norm(b.max - b.min);
}

class KdTree {
public:
    explicit KdTree(const std::vector<Vec3>& pts) : points_(pts) {
        std::vector<int> indices(points_.size());
        std::iota(indices.begin(), indices.end(), 0);
        nodes_.reserve(points_.size());
        root_ = build(indices, 0, static_cast<int>(indices.size()), 0);
    }

    std::vector<int> radiusSearch(const Vec3& query, double radius) const {
        std::vector<int> result;
        const double r2 = radius * radius;
        radiusSearch(root_, query, radius, r2, result);
        return result;
    }

private:
    struct Node {
        int point = -1;
        int axis = 0;
        int left = -1;
        int right = -1;
    };

    const std::vector<Vec3>& points_;
    std::vector<Node> nodes_;
    int root_ = -1;

    static double coord(const Vec3& p, int axis) {
        if (axis == 0) return p.x;
        if (axis == 1) return p.y;
        return p.z;
    }

    int build(std::vector<int>& idx, int begin, int end, int depth) {
        if (begin >= end) return -1;
        const int axis = depth % 3;
        const int mid = begin + (end - begin) / 2;
        std::nth_element(idx.begin() + begin, idx.begin() + mid, idx.begin() + end,
                         [&](int a, int b) { return coord(points_[a], axis) < coord(points_[b], axis); });

        const int nodeIndex = static_cast<int>(nodes_.size());
        nodes_.push_back({idx[mid], axis, -1, -1});
        nodes_[nodeIndex].left = build(idx, begin, mid, depth + 1);
        nodes_[nodeIndex].right = build(idx, mid + 1, end, depth + 1);
        return nodeIndex;
    }

    void radiusSearch(int nodeIndex, const Vec3& query, double radius, double r2, std::vector<int>& result) const {
        if (nodeIndex < 0) return;
        const Node& n = nodes_[nodeIndex];
        const Vec3& p = points_[n.point];
        if (norm2(p - query) <= r2) result.push_back(n.point);

        const double diff = coord(query, n.axis) - coord(p, n.axis);
        const int nearChild = diff <= 0.0 ? n.left : n.right;
        const int farChild = diff <= 0.0 ? n.right : n.left;
        radiusSearch(nearChild, query, radius, r2, result);
        if (std::abs(diff) <= radius) {
            radiusSearch(farChild, query, radius, r2, result);
        }
    }
};

struct VoxelKey {
    int64_t x;
    int64_t y;
    int64_t z;

    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& k) const {
        std::size_t h = 1469598103934665603ull;
        auto mix = [&](int64_t v) {
            h ^= static_cast<std::size_t>(v + 0x9e3779b97f4a7c15ll);
            h *= 1099511628211ull;
        };
        mix(k.x);
        mix(k.y);
        mix(k.z);
        return h;
    }
};

struct Accum {
    Vec3 sum;
    int count = 0;
};

static std::vector<Vec3> voxelDownsample(const std::vector<Vec3>& points, double voxelSize) {
    if (voxelSize <= 0.0) return points;
    std::unordered_map<VoxelKey, Accum, VoxelHash> buckets;
    buckets.reserve(points.size());

    for (const auto& p : points) {
        VoxelKey key{
            static_cast<int64_t>(std::floor(p.x / voxelSize)),
            static_cast<int64_t>(std::floor(p.y / voxelSize)),
            static_cast<int64_t>(std::floor(p.z / voxelSize))
        };
        auto& a = buckets[key];
        a.sum += p;
        ++a.count;
    }

    std::vector<Vec3> out;
    out.reserve(buckets.size());
    for (const auto& kv : buckets) {
        out.push_back(kv.second.sum / static_cast<double>(kv.second.count));
    }
    return out;
}

static std::vector<Vec3> loadPointCloud(const fs::path& file) {
    std::ifstream in(file);
    if (!in) {
        throw std::runtime_error("Cannot open input file: " + file.string());
    }

    std::vector<Vec3> points;
    points.reserve(50000);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        double x = 0.0, y = 0.0, z = 0.0;
        if (iss >> x >> y >> z) {
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                points.emplace_back(x, y, z);
            }
        }
    }
    return points;
}

static void writePointCloud(const fs::path& file, const std::vector<Vec3>& points) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) {
        throw std::runtime_error("Cannot open output file: " + file.string());
    }
    out << std::fixed << std::setprecision(8);
    for (const auto& p : points) {
        out << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
}

struct Options {
    fs::path input = R"(E:\PTv3_300_4leg_4ear)";
    std::optional<fs::path> output;
    std::string method = "curve";
    double sourceVoxel = 0.008;
    double seedVoxel = 0.04;
    int iterations = 30;
    double radiusScale = 2.5;
    double repulsion = 0.04;
    int maxSeeds = 1000;
    int joints = 22;
};

static void printUsage() {
    std::cout
        << "Usage: pig_skeleton_l1_median [options]\n"
        << "  --input <dir-or-file>       Dataset root or one point file\n"
        << "  --output <dir>              Output directory. Default: beside each input file\n"
        << "  --method <curve|slice|l1|paper-l1|paper-std32|paper-l1-improved>   Skeleton method, default curve\n"
        << "  --source-voxel <meters>     Source downsample voxel, default 0.008\n"
        << "  --seed-voxel <meters>       Initial skeleton voxel, default 0.04\n"
        << "  --iterations <n>            L1-median iterations, default 30\n"
        << "  --radius-scale <value>      Neighborhood radius = seedVoxel * scale, default 2.5\n"
        << "  --repulsion <value>         Repulsion strength, default 0.04\n"
        << "  --max-seeds <n>             Cap initial skeleton points, default 1000\n"
        << "  --joints <n>                Principal-axis sampled joints, default 22\n";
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
        } else if (arg == "--output") {
            opt.output = fs::path(needValue(arg));
        } else if (arg == "--method") {
            opt.method = needValue(arg);
        } else if (arg == "--source-voxel") {
            opt.sourceVoxel = std::stod(needValue(arg));
        } else if (arg == "--seed-voxel") {
            opt.seedVoxel = std::stod(needValue(arg));
        } else if (arg == "--iterations") {
            opt.iterations = std::stoi(needValue(arg));
        } else if (arg == "--radius-scale") {
            opt.radiusScale = std::stod(needValue(arg));
        } else if (arg == "--repulsion") {
            opt.repulsion = std::stod(needValue(arg));
        } else if (arg == "--max-seeds") {
            opt.maxSeeds = std::stoi(needValue(arg));
        } else if (arg == "--joints") {
            opt.joints = std::stoi(needValue(arg));
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    return opt;
}

static Vec3 centroid(const std::vector<Vec3>& points);
static std::vector<Vec3> extractPaperStd32Skeleton(const std::vector<Vec3>& input, const Options& opt);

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

struct PigFrame {
    Vec3 origin;
    Vec3 u;
    Vec3 v;
};

struct LocalPoint {
    double s;
    double t;
    double z;
};

static PigFrame computePigFrame(const std::vector<Vec3>& points) {
    const Vec3 c = centroid(points);
    double cxx = 0.0;
    double cxy = 0.0;
    double cyy = 0.0;
    for (const auto& p : points) {
        const double dx = p.x - c.x;
        const double dy = p.y - c.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }

    double ux = 1.0;
    double uy = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double nx = cxx * ux + cxy * uy;
        const double ny = cxy * ux + cyy * uy;
        const double n = std::hypot(nx, ny);
        if (n < 1e-12) break;
        ux = nx / n;
        uy = ny / n;
    }
    // The aligned data uses +X as the head direction. PCA has an arbitrary sign,
    // so lock the local body axis to +X before any semantic ordering.
    if (ux < 0.0) {
        ux = -ux;
        uy = -uy;
    }
    return {c, {ux, uy, 0.0}, {-uy, ux, 0.0}};
}

static LocalPoint toLocal(const Vec3& p, const PigFrame& f) {
    const Vec3 d = p - f.origin;
    return {dot(d, f.u), dot(d, f.v), p.z};
}

static Vec3 toWorld(const LocalPoint& p, const PigFrame& f) {
    return f.origin + f.u * p.s + f.v * p.t + Vec3{0.0, 0.0, p.z - f.origin.z};
}

static void robustSmoothChain(std::vector<LocalPoint>& chain, int medianRadius, int meanRadius) {
    if (chain.size() < 5) return;

    std::vector<LocalPoint> medianed = chain;
    for (std::size_t i = 0; i < chain.size(); ++i) {
        const std::size_t begin = i < static_cast<std::size_t>(medianRadius) ? 0 : i - static_cast<std::size_t>(medianRadius);
        const std::size_t end = std::min(chain.size() - 1, i + static_cast<std::size_t>(medianRadius));
        std::vector<double> tv;
        std::vector<double> zv;
        tv.reserve(end - begin + 1);
        zv.reserve(end - begin + 1);
        for (std::size_t j = begin; j <= end; ++j) {
            tv.push_back(chain[j].t);
            zv.push_back(chain[j].z);
        }
        medianed[i].t = percentile(tv, 0.50);
        medianed[i].z = percentile(zv, 0.50);
    }

    std::vector<LocalPoint> smoothed = medianed;
    const double sigma = std::max(1.0, static_cast<double>(meanRadius) * 0.55);
    for (std::size_t i = 0; i < medianed.size(); ++i) {
        const std::size_t begin = i < static_cast<std::size_t>(meanRadius) ? 0 : i - static_cast<std::size_t>(meanRadius);
        const std::size_t end = std::min(medianed.size() - 1, i + static_cast<std::size_t>(meanRadius));
        double sw = 0.0;
        LocalPoint acc{0.0, 0.0, 0.0};
        for (std::size_t j = begin; j <= end; ++j) {
            const double d = static_cast<double>(j > i ? j - i : i - j);
            const double w = std::exp(-0.5 * (d / sigma) * (d / sigma));
            acc.s += medianed[j].s * w;
            acc.t += medianed[j].t * w;
            acc.z += medianed[j].z * w;
            sw += w;
        }
        smoothed[i] = {acc.s / sw, acc.t / sw, acc.z / sw};
    }

    chain.swap(smoothed);
}

static std::vector<Vec3> extractSliceSkeleton(const std::vector<Vec3>& input, const Options& opt) {
    const std::vector<Vec3> source = voxelDownsample(input, opt.sourceVoxel);
    if (source.empty()) return {};

    const PigFrame frame = computePigFrame(source);
    std::vector<LocalPoint> local;
    local.reserve(source.size());
    std::vector<double> ss;
    std::vector<double> zs;
    ss.reserve(source.size());
    zs.reserve(source.size());
    for (const auto& p : source) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        ss.push_back(q.s);
        zs.push_back(q.z);
    }

    const double sMin = percentile(ss, 0.01);
    const double sMax = percentile(ss, 0.99);
    const double zLow = percentile(zs, 0.03);
    const double zHigh = percentile(zs, 0.97);
    const double height = std::max(zHigh - zLow, 1e-6);
    const double sliceStep = std::max(opt.seedVoxel * 0.75, 0.018);
    const int bins = std::clamp(static_cast<int>(std::ceil((sMax - sMin) / sliceStep)), 24, 120);
    const double binW = (sMax - sMin) / static_cast<double>(bins);

    std::vector<std::vector<int>> byBin(static_cast<std::size_t>(bins));
    for (int i = 0; i < static_cast<int>(local.size()); ++i) {
        if (local[static_cast<std::size_t>(i)].s < sMin || local[static_cast<std::size_t>(i)].s > sMax) continue;
        int b = static_cast<int>((local[static_cast<std::size_t>(i)].s - sMin) / std::max(binW, 1e-9));
        b = std::clamp(b, 0, bins - 1);
        byBin[static_cast<std::size_t>(b)].push_back(i);
    }

    std::vector<LocalPoint> trunk;
    trunk.reserve(static_cast<std::size_t>(bins));
    for (int b = 0; b < bins; ++b) {
        const auto& ids = byBin[static_cast<std::size_t>(b)];
        if (ids.size() < 25) continue;

        std::vector<double> tv;
        std::vector<double> zv;
        tv.reserve(ids.size());
        zv.reserve(ids.size());
        for (int id : ids) {
            tv.push_back(local[static_cast<std::size_t>(id)].t);
            zv.push_back(local[static_cast<std::size_t>(id)].z);
        }

        const double t08 = percentile(tv, 0.08);
        const double t50 = percentile(tv, 0.50);
        const double t92 = percentile(tv, 0.92);
        const double z05 = percentile(zv, 0.05);
        const double z92 = percentile(zv, 0.92);
        const double localHeight = std::max(z92 - z05, 1e-6);
        const double bodyFloor = z05 + localHeight * 0.34;
        const double bodyCeil = z92 + localHeight * 0.08;
        const double halfWidth = std::max((t92 - t08) * 0.55, 1e-6);

        std::vector<double> bodyS;
        std::vector<double> bodyT;
        std::vector<double> bodyZ;
        for (int id : ids) {
            const auto& p = local[static_cast<std::size_t>(id)];
            if (std::abs(p.t - t50) <= halfWidth && p.z >= bodyFloor && p.z <= bodyCeil) {
                bodyS.push_back(p.s);
                bodyT.push_back(p.t);
                bodyZ.push_back(p.z);
            }
        }
        if (bodyS.size() < 10) {
            for (int id : ids) {
                bodyS.push_back(local[static_cast<std::size_t>(id)].s);
                bodyT.push_back(local[static_cast<std::size_t>(id)].t);
                bodyZ.push_back(local[static_cast<std::size_t>(id)].z);
            }
        }

        const double bodyT08 = percentile(bodyT, 0.08);
        const double bodyT92 = percentile(bodyT, 0.92);
        const double bodyZ06 = percentile(bodyZ, 0.06);
        const double bodyZ94 = percentile(bodyZ, 0.94);
        trunk.push_back({
            (sMin + (static_cast<double>(b) + 0.5) * binW),
            (bodyT08 + bodyT92) * 0.5,
            bodyZ06 + (bodyZ94 - bodyZ06) * 0.47
        });
    }

    robustSmoothChain(trunk, 2, 4);

    std::vector<Vec3> skeleton;
    skeleton.reserve(trunk.size() + 40);
    for (const auto& p : trunk) skeleton.push_back(toWorld(p, frame));

    // Coarse leg branches from low points. They are grouped in horizontal (length, width)
    // coordinates, then connected upward to the nearest trunk center.
    std::vector<LocalPoint> low;
    for (const auto& p : local) {
        if (p.s >= sMin && p.s <= sMax && p.z < zLow + height * 0.42) {
            low.push_back(p);
        }
    }
    if (low.size() > 100 && trunk.size() > 5) {
        std::array<LocalPoint, 4> centers{{
            {percentile(ss, 0.25), -0.12, zLow},
            {percentile(ss, 0.25),  0.12, zLow},
            {percentile(ss, 0.75), -0.12, zLow},
            {percentile(ss, 0.75),  0.12, zLow}
        }};
        std::vector<double> ts;
        ts.reserve(local.size());
        for (const auto& p : local) ts.push_back(p.t);
        const double t25 = percentile(ts, 0.25);
        const double t75 = percentile(ts, 0.75);
        centers[0].t = t25;
        centers[1].t = t75;
        centers[2].t = t25;
        centers[3].t = t75;

        std::array<std::vector<int>, 4> groups;
        for (int iter = 0; iter < 12; ++iter) {
            for (auto& g : groups) g.clear();
            for (int i = 0; i < static_cast<int>(low.size()); ++i) {
                int best = 0;
                double bestD = std::numeric_limits<double>::infinity();
                for (int k = 0; k < 4; ++k) {
                    const double ds = low[static_cast<std::size_t>(i)].s - centers[static_cast<std::size_t>(k)].s;
                    const double dt = low[static_cast<std::size_t>(i)].t - centers[static_cast<std::size_t>(k)].t;
                    const double d = ds * ds + dt * dt * 2.0;
                    if (d < bestD) {
                        bestD = d;
                        best = k;
                    }
                }
                groups[static_cast<std::size_t>(best)].push_back(i);
            }
            for (int k = 0; k < 4; ++k) {
                if (groups[static_cast<std::size_t>(k)].size() < 20) continue;
                std::vector<double> gs;
                std::vector<double> gt;
                std::vector<double> gz;
                for (int id : groups[static_cast<std::size_t>(k)]) {
                    gs.push_back(low[static_cast<std::size_t>(id)].s);
                    gt.push_back(low[static_cast<std::size_t>(id)].t);
                    gz.push_back(low[static_cast<std::size_t>(id)].z);
                }
                centers[static_cast<std::size_t>(k)] = {percentile(gs, 0.50), percentile(gt, 0.50), percentile(gz, 0.50)};
            }
        }

        for (int k = 0; k < 4; ++k) {
            const auto& g = groups[static_cast<std::size_t>(k)];
            if (g.size() < 40) continue;
            std::vector<double> gs;
            std::vector<double> gt;
            std::vector<double> gz;
            gs.reserve(g.size());
            gt.reserve(g.size());
            gz.reserve(g.size());
            for (int id : g) {
                gs.push_back(low[static_cast<std::size_t>(id)].s);
                gt.push_back(low[static_cast<std::size_t>(id)].t);
                gz.push_back(low[static_cast<std::size_t>(id)].z);
            }
            const double legS = percentile(gs, 0.50);
            const double legT = percentile(gt, 0.50);
            const double footZ = percentile(gz, 0.08);

            auto nearest = std::min_element(trunk.begin(), trunk.end(), [&](const LocalPoint& a, const LocalPoint& b) {
                return std::abs(a.s - legS) < std::abs(b.s - legS);
            });
            if (nearest == trunk.end()) continue;
            const double topZ = nearest->z - height * 0.24;
            const int branchPoints = 6;
            for (int i = 1; i <= branchPoints; ++i) {
                const double a = static_cast<double>(i) / static_cast<double>(branchPoints);
                LocalPoint bp{
                    nearest->s * (1.0 - a) + legS * a,
                    nearest->t * (1.0 - a) + legT * a,
                    topZ * (1.0 - a) + footZ * a
                };
                skeleton.push_back(toWorld(bp, frame));
            }
        }
    }

    return skeleton;
}

static std::vector<Vec3> extractCurveSkeleton(const std::vector<Vec3>& input, const Options& opt) {
    const std::vector<Vec3> source = voxelDownsample(input, opt.sourceVoxel);
    if (source.empty()) return {};

    const PigFrame frame = computePigFrame(source);
    std::vector<LocalPoint> local;
    local.reserve(source.size());
    std::vector<double> ss;
    std::vector<double> ts;
    std::vector<double> zs;
    ss.reserve(source.size());
    ts.reserve(source.size());
    zs.reserve(source.size());
    for (const auto& p : source) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        ss.push_back(q.s);
        ts.push_back(q.t);
        zs.push_back(q.z);
    }

    const double sMin = percentile(ss, 0.01);
    const double sMax = percentile(ss, 0.99);
    const double tMin = percentile(ts, 0.02);
    const double tMax = percentile(ts, 0.98);
    const double zLow = percentile(zs, 0.03);
    const double zHigh = percentile(zs, 0.97);
    const double height = std::max(zHigh - zLow, 1e-6);
    const double length = std::max(sMax - sMin, 1e-6);
    const double width = std::max(tMax - tMin, 1e-6);

    std::vector<LocalPoint> body;
    body.reserve(local.size());
    for (const auto& p : local) {
        if (p.s >= sMin && p.s <= sMax && p.z >= zLow + height * 0.28 && p.z <= zHigh + height * 0.05) {
            body.push_back(p);
        }
    }
    if (body.size() < 100) body = local;

    const int nodeCount = std::clamp(static_cast<int>(std::ceil(length / std::max(opt.seedVoxel * 0.85, 0.026))), 22, 52);
    std::vector<LocalPoint> chain;
    chain.reserve(static_cast<std::size_t>(nodeCount));
    for (int i = 0; i < nodeCount; ++i) {
        const double a = nodeCount == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(nodeCount - 1);
        const double s0 = sMin * (1.0 - a) + sMax * a;
        const double window = std::max(length / static_cast<double>(nodeCount) * 1.7, opt.seedVoxel * 1.4);
        std::vector<double> ws;
        std::vector<double> wt;
        std::vector<double> wz;
        for (const auto& p : body) {
            if (std::abs(p.s - s0) <= window) {
                ws.push_back(p.s);
                wt.push_back(p.t);
                wz.push_back(p.z);
            }
        }
        if (ws.size() < 20) {
            chain.push_back({s0, (tMin + tMax) * 0.5, zLow + height * 0.55});
            continue;
        }
        chain.push_back({
            s0,
            (percentile(wt, 0.08) + percentile(wt, 0.92)) * 0.5,
            percentile(wz, 0.08) + (percentile(wz, 0.94) - percentile(wz, 0.08)) * 0.46
        });
    }
    robustSmoothChain(chain, 2, 5);

    const double maxAssignDist2 = (std::max(width * 0.75, opt.seedVoxel * 3.5) * std::max(width * 0.75, opt.seedVoxel * 3.5));
    for (int iter = 0; iter < 14; ++iter) {
        std::vector<std::vector<int>> groups(chain.size());
        for (int i = 0; i < static_cast<int>(body.size()); ++i) {
            const auto& p = body[static_cast<std::size_t>(i)];
            int best = -1;
            double bestD = std::numeric_limits<double>::infinity();
            for (int k = 0; k < static_cast<int>(chain.size()); ++k) {
                const double ds = p.s - chain[static_cast<std::size_t>(k)].s;
                const double dt = p.t - chain[static_cast<std::size_t>(k)].t;
                const double d = ds * ds + dt * dt;
                if (d < bestD) {
                    bestD = d;
                    best = k;
                }
            }
            if (best >= 0 && bestD <= maxAssignDist2) {
                groups[static_cast<std::size_t>(best)].push_back(i);
            }
        }

        std::vector<LocalPoint> updated = chain;
        for (std::size_t k = 0; k < chain.size(); ++k) {
            const auto& ids = groups[k];
            if (ids.size() < 18) continue;
            std::vector<double> gs;
            std::vector<double> gt;
            std::vector<double> gz;
            gs.reserve(ids.size());
            gt.reserve(ids.size());
            gz.reserve(ids.size());
            for (int id : ids) {
                const auto& p = body[static_cast<std::size_t>(id)];
                gs.push_back(p.s);
                gt.push_back(p.t);
                gz.push_back(p.z);
            }
            const LocalPoint target{
                (percentile(gs, 0.10) + percentile(gs, 0.90)) * 0.5,
                (percentile(gt, 0.08) + percentile(gt, 0.92)) * 0.5,
                percentile(gz, 0.08) + (percentile(gz, 0.94) - percentile(gz, 0.08)) * 0.46
            };
            const double relax = 0.42;
            updated[k] = {
                chain[k].s * (1.0 - relax) + target.s * relax,
                chain[k].t * (1.0 - relax) + target.t * relax,
                chain[k].z * (1.0 - relax) + target.z * relax
            };
        }

        chain.swap(updated);
        robustSmoothChain(chain, 1, 4);
    }

    // Keep endpoints ordered along the original body axis, but allow the middle to curve.
    std::sort(chain.begin(), chain.end(), [](const LocalPoint& a, const LocalPoint& b) {
        return a.s < b.s;
    });
    robustSmoothChain(chain, 1, 5);

    std::vector<Vec3> skeleton;
    skeleton.reserve(chain.size() + 40);
    for (const auto& p : chain) skeleton.push_back(toWorld(p, frame));

    std::vector<LocalPoint> low;
    for (const auto& p : local) {
        if (p.s >= sMin && p.s <= sMax && p.z < zLow + height * 0.42) {
            low.push_back(p);
        }
    }
    if (low.size() > 100 && chain.size() > 5) {
        std::array<LocalPoint, 4> centers{{
            {percentile(ss, 0.25), percentile(ts, 0.25), zLow},
            {percentile(ss, 0.25), percentile(ts, 0.75), zLow},
            {percentile(ss, 0.75), percentile(ts, 0.25), zLow},
            {percentile(ss, 0.75), percentile(ts, 0.75), zLow}
        }};
        std::array<std::vector<int>, 4> groups;
        for (int iter = 0; iter < 12; ++iter) {
            for (auto& g : groups) g.clear();
            for (int i = 0; i < static_cast<int>(low.size()); ++i) {
                int best = 0;
                double bestD = std::numeric_limits<double>::infinity();
                for (int k = 0; k < 4; ++k) {
                    const double ds = low[static_cast<std::size_t>(i)].s - centers[static_cast<std::size_t>(k)].s;
                    const double dt = low[static_cast<std::size_t>(i)].t - centers[static_cast<std::size_t>(k)].t;
                    const double d = ds * ds + dt * dt * 1.7;
                    if (d < bestD) {
                        bestD = d;
                        best = k;
                    }
                }
                groups[static_cast<std::size_t>(best)].push_back(i);
            }
            for (int k = 0; k < 4; ++k) {
                if (groups[static_cast<std::size_t>(k)].size() < 20) continue;
                std::vector<double> gs;
                std::vector<double> gt;
                std::vector<double> gz;
                for (int id : groups[static_cast<std::size_t>(k)]) {
                    gs.push_back(low[static_cast<std::size_t>(id)].s);
                    gt.push_back(low[static_cast<std::size_t>(id)].t);
                    gz.push_back(low[static_cast<std::size_t>(id)].z);
                }
                centers[static_cast<std::size_t>(k)] = {percentile(gs, 0.50), percentile(gt, 0.50), percentile(gz, 0.50)};
            }
        }

        for (int k = 0; k < 4; ++k) {
            const auto& g = groups[static_cast<std::size_t>(k)];
            if (g.size() < 40) continue;
            std::vector<double> gs;
            std::vector<double> gt;
            std::vector<double> gz;
            for (int id : g) {
                gs.push_back(low[static_cast<std::size_t>(id)].s);
                gt.push_back(low[static_cast<std::size_t>(id)].t);
                gz.push_back(low[static_cast<std::size_t>(id)].z);
            }
            const double legS = percentile(gs, 0.50);
            const double legT = percentile(gt, 0.50);
            const double footZ = percentile(gz, 0.08);
            auto nearest = std::min_element(chain.begin(), chain.end(), [&](const LocalPoint& a, const LocalPoint& b) {
                const double ad = (a.s - legS) * (a.s - legS) + (a.t - legT) * (a.t - legT);
                const double bd = (b.s - legS) * (b.s - legS) + (b.t - legT) * (b.t - legT);
                return ad < bd;
            });
            if (nearest == chain.end()) continue;
            const double topZ = nearest->z - height * 0.22;
            const int branchPoints = 6;
            for (int i = 1; i <= branchPoints; ++i) {
                const double a = static_cast<double>(i) / static_cast<double>(branchPoints);
                LocalPoint bp{
                    nearest->s * (1.0 - a) + legS * a,
                    nearest->t * (1.0 - a) + legT * a,
                    topZ * (1.0 - a) + footZ * a
                };
                skeleton.push_back(toWorld(bp, frame));
            }
        }
    }

    return skeleton;
}

static std::vector<fs::path> collectInputs(const fs::path& input) {
    std::vector<fs::path> files;
    if (fs::is_regular_file(input)) {
        files.push_back(input);
        return files;
    }

    for (const auto& entry : fs::directory_iterator(input)) {
        if (!entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        if (!std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            continue;
        }
        const fs::path candidate = entry.path() / (name + ".txt");
        if (fs::exists(candidate)) {
            files.push_back(candidate);
        }
    }

    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        const int ai = std::stoi(a.stem().string());
        const int bi = std::stoi(b.stem().string());
        return ai < bi;
    });
    return files;
}

static void capSeeds(std::vector<Vec3>& seeds, int maxSeeds) {
    if (maxSeeds <= 0 || static_cast<int>(seeds.size()) <= maxSeeds) return;
    std::vector<Vec3> capped;
    capped.reserve(maxSeeds);
    const double step = static_cast<double>(seeds.size()) / static_cast<double>(maxSeeds);
    for (int i = 0; i < maxSeeds; ++i) {
        capped.push_back(seeds[static_cast<std::size_t>(i * step)]);
    }
    seeds.swap(capped);
}

static std::vector<Vec3> extractL1MedianSkeleton(const std::vector<Vec3>& input, const Options& opt) {
    std::vector<Vec3> source = voxelDownsample(input, opt.sourceVoxel);
    std::vector<Vec3> skeleton = voxelDownsample(input, opt.seedVoxel);
    capSeeds(skeleton, opt.maxSeeds);

    if (source.empty() || skeleton.empty()) return {};

    const KdTree sourceTree(source);
    const double h = std::max(opt.seedVoxel * opt.radiusScale, diagonal(computeBounds(source)) * 0.02);
    const double eps = 1e-9;

    for (int iter = 0; iter < opt.iterations; ++iter) {
        KdTree skeletonTree(skeleton);
        std::vector<Vec3> next = skeleton;

        for (std::size_t i = 0; i < skeleton.size(); ++i) {
            const Vec3& x = skeleton[i];
            auto neighbors = sourceTree.radiusSearch(x, h);
            if (neighbors.empty()) {
                neighbors = sourceTree.radiusSearch(x, h * 2.0);
            }
            if (neighbors.empty()) continue;

            Vec3 attract;
            double weightSum = 0.0;
            for (int idx : neighbors) {
                const Vec3 diff = x - source[idx];
                const double d = std::max(norm(diff), eps);
                const double theta = std::exp(-4.0 * (d / h) * (d / h));
                const double w = theta / d;
                attract += source[idx] * w;
                weightSum += w;
            }
            attract = attract / std::max(weightSum, eps);

            Vec3 repel;
            int repelCount = 0;
            const auto skelNeighbors = skeletonTree.radiusSearch(x, h);
            for (int j : skelNeighbors) {
                if (j == static_cast<int>(i)) continue;
                const Vec3 diff = x - skeleton[static_cast<std::size_t>(j)];
                const double d = std::max(norm(diff), eps);
                const double theta = std::exp(-4.0 * (d / h) * (d / h));
                repel += diff * (theta / (d * d));
                ++repelCount;
            }
            if (repelCount > 0) {
                repel = repel * (opt.repulsion * h * h / static_cast<double>(repelCount));
            }

            next[i] = attract + repel;
        }

        skeleton.swap(next);
    }

    return voxelDownsample(skeleton, opt.seedVoxel * 0.35);
}

static std::vector<Vec3> addEllipseBellyRepairPoints(const std::vector<Vec3>& source, const Options& opt) {
    if (source.empty()) return {};
    const PigFrame frame = computePigFrame(source);

    std::vector<LocalPoint> local;
    local.reserve(source.size());
    std::vector<double> ss, ts, zs;
    ss.reserve(source.size());
    ts.reserve(source.size());
    zs.reserve(source.size());
    for (const auto& p : source) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        ss.push_back(q.s);
        ts.push_back(q.t);
        zs.push_back(q.z);
    }

    const double sMin = percentile(ss, 0.02);
    const double sMax = percentile(ss, 0.98);
    const double zLow = percentile(zs, 0.02);
    const double zHigh = percentile(zs, 0.98);
    const double length = std::max(sMax - sMin, 1e-9);
    const double globalHeight = std::max(zHigh - zLow, 1e-9);
    const int bins = std::clamp(static_cast<int>(std::ceil(length / std::max(opt.seedVoxel * 1.25, 0.045))), 18, 42);
    const double binW = length / static_cast<double>(bins);

    std::vector<Vec3> out = source;
    out.reserve(source.size() + static_cast<std::size_t>(bins * 24));
    for (int b = 0; b < bins; ++b) {
        const double s0 = sMin + (static_cast<double>(b) + 0.5) * binW;
        std::vector<LocalPoint> slice;
        for (const auto& p : local) {
            if (std::abs(p.s - s0) <= binW * 0.70) slice.push_back(p);
        }
        if (slice.size() < 40) continue;

        std::vector<double> layerTAll;
        std::vector<double> layerZAll;
        layerTAll.reserve(slice.size());
        layerZAll.reserve(slice.size());
        for (const auto& p : slice) {
            layerTAll.push_back(p.t);
            layerZAll.push_back(p.z);
        }
        const double t02 = percentile(layerTAll, 0.02);
        const double t98 = percentile(layerTAll, 0.98);
        const double z02 = percentile(layerZAll, 0.02);
        const double z98 = percentile(layerZAll, 0.98);
        const double sliceW = std::max(t98 - t02, 1e-9);
        const double sliceH = std::max(z98 - z02, 1e-9);

        // Estimate the torso cross-section by keeping Z layers that are wide in
        // Y. Narrow low layers are usually legs; wide layers are torso/head.
        const int zBins = 28;
        std::vector<std::vector<double>> byZ(static_cast<std::size_t>(zBins));
        for (const auto& p : slice) {
            if (p.z < z02 || p.z > z98 || p.t < t02 || p.t > t98) continue;
            int zb = static_cast<int>((p.z - z02) / sliceH * static_cast<double>(zBins));
            zb = std::clamp(zb, 0, zBins - 1);
            byZ[static_cast<std::size_t>(zb)].push_back(p.t);
        }

        std::vector<double> bodyZ, bodyTLo, bodyTHi;
        double maxSpan = 0.0;
        std::vector<double> spans(static_cast<std::size_t>(zBins), 0.0);
        for (int zb = 0; zb < zBins; ++zb) {
            auto& layer = byZ[static_cast<std::size_t>(zb)];
            if (layer.size() < 4) continue;
            std::sort(layer.begin(), layer.end());
            const double lo = percentile(layer, 0.08);
            const double hi = percentile(layer, 0.92);
            spans[static_cast<std::size_t>(zb)] = hi - lo;
            maxSpan = std::max(maxSpan, hi - lo);
        }
        if (maxSpan < 0.03) continue;
        const double minSpan = maxSpan * 0.35;
        for (int zb = 0; zb < zBins; ++zb) {
            if (spans[static_cast<std::size_t>(zb)] < minSpan) continue;
            const auto& layer = byZ[static_cast<std::size_t>(zb)];
            if (layer.size() < 4) continue;
            const double zc = z02 + (static_cast<double>(zb) + 0.5) * sliceH / static_cast<double>(zBins);
            if (zc < z02 + sliceH * 0.08) continue;
            bodyZ.push_back(zc);
            bodyTLo.push_back(percentile(layer, 0.08));
            bodyTHi.push_back(percentile(layer, 0.92));
        }
        if (bodyZ.size() < 4) continue;

        const double cz = (percentile(bodyZ, 0.06) + percentile(bodyZ, 0.94)) * 0.5;
        const double rz = std::max((percentile(bodyZ, 0.94) - percentile(bodyZ, 0.06)) * 0.5, globalHeight * 0.10);
        const double ct = (percentile(bodyTLo, 0.15) + percentile(bodyTHi, 0.85)) * 0.5;
        const double rt = std::max((percentile(bodyTHi, 0.85) - percentile(bodyTLo, 0.15)) * 0.5, 0.025);
        if (rz <= 0.0 || rt <= 0.0) continue;

        // Add a sparse ellipse contour plus a few interior medial samples. This
        // imitates the paper's missing abdominal contour repair before L1.
        for (int k = 0; k < 18; ++k) {
            const double ang = 2.0 * 3.14159265358979323846 * static_cast<double>(k) / 18.0;
            LocalPoint ep{s0, ct + rt * std::cos(ang), cz + rz * std::sin(ang)};
            out.push_back(toWorld(ep, frame));
        }
        for (double r : {0.0, 0.35, 0.65}) {
            LocalPoint mp{s0, ct, cz - rz * r * 0.35};
            out.push_back(toWorld(mp, frame));
        }
    }
    return voxelDownsample(out, opt.sourceVoxel);
}

static std::vector<Vec3> extractDensityWeightedL1Skeleton(const std::vector<Vec3>& input, const Options& opt) {
    std::vector<Vec3> source0 = voxelDownsample(input, opt.sourceVoxel);
    if (source0.empty()) return {};
    std::vector<Vec3> repaired = addEllipseBellyRepairPoints(source0, opt);
    std::vector<Vec3> source = voxelDownsample(repaired, opt.sourceVoxel);
    std::vector<Vec3> semanticSeeds = extractPaperStd32Skeleton(repaired, opt);
    std::vector<Vec3> skeleton;
    const bool semanticInit = semanticSeeds.size() >= 20;
    if (semanticInit) {
        auto addSegment = [&](const Vec3& a, const Vec3& b) {
            const int n = std::max(2, static_cast<int>(std::ceil(norm(b - a) / std::max(opt.seedVoxel * 0.55, 0.012))));
            for (int i = 0; i < n; ++i) {
                const double t = n == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(n - 1);
                skeleton.push_back(a * (1.0 - t) + b * t);
            }
        };
        for (int i = 1; i < 20; ++i) {
            addSegment(semanticSeeds[static_cast<std::size_t>(i - 1)], semanticSeeds[static_cast<std::size_t>(i)]);
        }
        for (int start : {20, 23, 26, 29}) {
            if (semanticSeeds.size() >= static_cast<std::size_t>(start + 3)) {
                addSegment(semanticSeeds[static_cast<std::size_t>(start)], semanticSeeds[static_cast<std::size_t>(start + 1)]);
                addSegment(semanticSeeds[static_cast<std::size_t>(start + 1)], semanticSeeds[static_cast<std::size_t>(start + 2)]);
            }
        }
        skeleton = voxelDownsample(skeleton, opt.seedVoxel * 0.38);
    }
    if (skeleton.empty()) skeleton = voxelDownsample(repaired, opt.seedVoxel);
    capSeeds(skeleton, opt.maxSeeds);
    if (source.empty() || skeleton.empty()) return {};

    const double h = std::max(opt.seedVoxel * opt.radiusScale, diagonal(computeBounds(source)) * 0.02);
    const double eps = 1e-9;
    const KdTree sourceTree(source);

    // Local density quantization/weighting: dense head/ear/leg regions get a
    // smaller attraction weight, so they do not pull the medial skeleton away.
    std::vector<double> densityWeight(source.size(), 1.0);
    for (std::size_t i = 0; i < source.size(); ++i) {
        const auto nb = sourceTree.radiusSearch(source[i], std::max(h * 0.65, opt.sourceVoxel * 2.5));
        const double d = std::max<double>(static_cast<double>(nb.size()), 1.0);
        densityWeight[i] = 1.0 / std::sqrt(d);
    }
    const double meanW = std::accumulate(densityWeight.begin(), densityWeight.end(), 0.0) /
                         std::max<std::size_t>(densityWeight.size(), 1);
    for (auto& w : densityWeight) w = std::clamp(w / std::max(meanW, eps), 0.25, 3.0);

    for (int iter = 0; iter < opt.iterations; ++iter) {
        KdTree skeletonTree(skeleton);
        std::vector<Vec3> next = skeleton;

        for (std::size_t i = 0; i < skeleton.size(); ++i) {
            const Vec3& x = skeleton[i];
            auto neighbors = sourceTree.radiusSearch(x, h);
            if (neighbors.empty()) neighbors = sourceTree.radiusSearch(x, h * 2.0);
            if (neighbors.empty()) continue;

            Vec3 attract;
            double weightSum = 0.0;
            for (int idx : neighbors) {
                const Vec3 diff = x - source[static_cast<std::size_t>(idx)];
                const double d = std::max(norm(diff), eps);
                const double theta = std::exp(-4.0 * (d / h) * (d / h));
                const double w = densityWeight[static_cast<std::size_t>(idx)] * theta / d;
                attract += source[static_cast<std::size_t>(idx)] * w;
                weightSum += w;
            }
            attract = attract / std::max(weightSum, eps);

            Vec3 repel;
            double repelWeight = 0.0;
            const auto skelNeighbors = skeletonTree.radiusSearch(x, h);
            for (int j : skelNeighbors) {
                if (j == static_cast<int>(i)) continue;
                const Vec3 diff = x - skeleton[static_cast<std::size_t>(j)];
                const double d = std::max(norm(diff), eps);
                const double theta = std::exp(-4.0 * (d / h) * (d / h));
                const double w = theta / (d * d);
                repel += diff * w;
                repelWeight += w;
            }
            if (repelWeight > 0.0) {
                repel = repel * (opt.repulsion * h * h / repelWeight);
            }

            const double relax = semanticInit ? 0.22 : (iter < opt.iterations / 3 ? 0.72 : 0.58);
            next[i] = x * (1.0 - relax) + (attract + repel) * relax;
        }

        skeleton.swap(next);
        if (iter % 4 == 3) {
            skeleton = voxelDownsample(skeleton, opt.seedVoxel * 0.45);
        }
    }

    return voxelDownsample(skeleton, opt.seedVoxel * 0.32);
}

static Vec3 centroid(const std::vector<Vec3>& points) {
    Vec3 c;
    for (const auto& p : points) c += p;
    return points.empty() ? c : c / static_cast<double>(points.size());
}

static Vec3 principalAxisPowerIteration(const std::vector<Vec3>& points) {
    const Vec3 c = centroid(points);
    Vec3 v{1.0, 0.0, 0.0};
    for (int iter = 0; iter < 32; ++iter) {
        Vec3 mv;
        for (const auto& p : points) {
            const Vec3 d = p - c;
            mv += d * dot(d, v);
        }
        const double n = norm(mv);
        if (n < 1e-12) break;
        v = mv / n;
    }
    return v;
}

static std::vector<Vec3> samplePrincipalJoints(std::vector<Vec3> skeleton, int count) {
    if (skeleton.empty() || count <= 0) return {};
    if (static_cast<int>(skeleton.size()) <= count) return skeleton;

    const Vec3 c = centroid(skeleton);
    const Vec3 axis = principalAxisPowerIteration(skeleton);
    std::sort(skeleton.begin(), skeleton.end(), [&](const Vec3& a, const Vec3& b) {
        return dot(a - c, axis) < dot(b - c, axis);
    });

    std::vector<Vec3> joints;
    joints.reserve(count);
    for (int i = 0; i < count; ++i) {
        const double t = count == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(count - 1);
        const auto idx = static_cast<std::size_t>(std::round(t * static_cast<double>(skeleton.size() - 1)));
        joints.push_back(skeleton[idx]);
    }
    return joints;
}

static std::vector<Vec3> resampleOrderedPoints(std::vector<Vec3> points, int count) {
    if (points.empty() || count <= 0) return {};
    if (points.size() == 1) return std::vector<Vec3>(static_cast<std::size_t>(count), points.front());
    std::vector<double> arc(points.size(), 0.0);
    for (std::size_t i = 1; i < points.size(); ++i) {
        arc[i] = arc[i - 1] + norm(points[i] - points[i - 1]);
    }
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

static std::vector<Vec3> extractPaperStd32Skeleton(const std::vector<Vec3>& input, const Options& opt) {
    const std::vector<Vec3> source = voxelDownsample(input, opt.sourceVoxel);
    if (source.empty()) return {};

    const PigFrame frame = computePigFrame(source);
    std::vector<LocalPoint> local;
    local.reserve(source.size());
    std::vector<double> ss, ts, zs;
    ss.reserve(source.size());
    ts.reserve(source.size());
    zs.reserve(source.size());
    for (const auto& p : source) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        ss.push_back(q.s);
        ts.push_back(q.t);
        zs.push_back(q.z);
    }

    const double sMin = percentile(ss, 0.01);
    const double sMax = percentile(ss, 0.99);
    const double tMin = percentile(ts, 0.02);
    const double tMax = percentile(ts, 0.98);
    const double zLow = percentile(zs, 0.02);
    const double zHigh = percentile(zs, 0.98);
    const double length = std::max(sMax - sMin, 1e-9);
    const double width = std::max(tMax - tMin, 1e-9);
    const double height = std::max(zHigh - zLow, 1e-9);

    // Paper-style simplification: keep the full cloud, then sample the
    // head/trunk chain from local cross-sections. The first 3 joints are the
    // head branch and the next 17 are the torso branch. Low head points are not
    // removed. For each slice, estimate the medial body interval in Z instead
    // of following the dorsal contour; this is closer to the paper's skeleton
    // axis than the earlier body-length/backline-style curve.
    std::vector<LocalPoint> headBody;
    headBody.reserve(20);
    const int chainN = 20;
    for (int i = 0; i < chainN; ++i) {
        const double a = chainN == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(chainN - 1);
        // Aligned data is treated as +X=head, so the chain is ordered head -> rump.
        const double targetS = sMax * (1.0 - a) + sMin * a;
        double window = std::max(length / 38.0, opt.seedVoxel * 1.20);

        std::vector<LocalPoint> cand;
        for (int attempt = 0; attempt < 4; ++attempt) {
            cand.clear();
            for (const auto& p : local) {
                if (std::abs(p.s - targetS) <= window) cand.push_back(p);
            }
            if (cand.size() >= 35 || window >= length * 0.12) break;
            window *= 1.45;
        }

        if (cand.empty()) {
            headBody.push_back({targetS, (tMin + tMax) * 0.5, zLow + height * 0.55});
            continue;
        }

        std::vector<double> ct, cz;
        ct.reserve(cand.size());
        cz.reserve(cand.size());
        for (const auto& p : cand) {
            ct.push_back(p.t);
            cz.push_back(p.z);
        }

        const double t02 = percentile(ct, 0.02);
        const double t98 = percentile(ct, 0.98);
        const double z02 = percentile(cz, 0.02);
        const double z98 = percentile(cz, 0.98);
        const double sliceW = std::max(t98 - t02, 1e-9);
        const double sliceH = std::max(z98 - z02, 1e-9);
        const int zBins = 34;
        std::vector<std::vector<double>> byZ(static_cast<std::size_t>(zBins));
        for (const auto& p : cand) {
            if (p.t < t02 || p.t > t98 || p.z < z02 || p.z > z98) continue;
            int zb = static_cast<int>((p.z - z02) / sliceH * static_cast<double>(zBins));
            zb = std::clamp(zb, 0, zBins - 1);
            byZ[static_cast<std::size_t>(zb)].push_back(p.t);
        }

        std::vector<double> layerSpan(static_cast<std::size_t>(zBins), 0.0);
        std::vector<double> layerCenter(static_cast<std::size_t>(zBins), (t02 + t98) * 0.5);
        double maxSpan = 0.0;
        for (int zb = 0; zb < zBins; ++zb) {
            auto& layer = byZ[static_cast<std::size_t>(zb)];
            if (layer.size() < 4) continue;
            std::sort(layer.begin(), layer.end());
            const double lo = percentile(layer, 0.08);
            const double hi = percentile(layer, 0.92);
            layerSpan[static_cast<std::size_t>(zb)] = std::max(hi - lo, 0.0);
            layerCenter[static_cast<std::size_t>(zb)] = (lo + hi) * 0.5;
            maxSpan = std::max(maxSpan, layerSpan[static_cast<std::size_t>(zb)]);
        }

        std::vector<double> bodyZ;
        std::vector<double> bodyTCenter;
        const bool headRegion = a < 0.24;
        const double minLayerSpan = maxSpan * (headRegion ? 0.22 : 0.36);
        for (int zb = 0; zb < zBins; ++zb) {
            if (layerSpan[static_cast<std::size_t>(zb)] < minLayerSpan) continue;
            const double zc = z02 + (static_cast<double>(zb) + 0.5) * sliceH / static_cast<double>(zBins);
            // Very low wide layers are commonly two legs merged by projection;
            // keep them only if the slice is at the actual lowered-head end.
            if (!headRegion && zc < z02 + sliceH * 0.12) continue;
            bodyZ.push_back(zc);
            bodyTCenter.push_back(layerCenter[static_cast<std::size_t>(zb)]);
        }

        double medialT = (t02 + t98) * 0.5;
        double medialZ = z02 + (z98 - z02) * 0.46;
        if (bodyZ.size() >= 4) {
            const double bodyZLow = percentile(bodyZ, 0.06);
            const double bodyZHigh = percentile(bodyZ, 0.94);
            medialT = percentile(bodyTCenter, 0.50);
            medialZ = bodyZLow + (bodyZHigh - bodyZLow) * 0.50;
        } else {
            medialT = (t02 + t98) * 0.5;
            medialZ = z02 + (z98 - z02) * 0.46;
        }

        headBody.push_back({
            targetS,
            medialT,
            medialZ
        });
    }

    // Smooth the torso moderately and the head lightly, so low-head curvature
    // is retained instead of being pulled up to the back contour.
    if (headBody.size() == 20) {
        std::vector<LocalPoint> torso(headBody.begin() + 3, headBody.end());
        robustSmoothChain(torso, 1, 3);
        for (std::size_t i = 0; i < torso.size(); ++i) headBody[i + 3] = torso[i];
        std::vector<LocalPoint> neck(headBody.begin(), headBody.begin() + 6);
        robustSmoothChain(neck, 1, 1);
        for (std::size_t i = 0; i < neck.size(); ++i) {
            const double keep = i < 3 ? 0.82 : 0.58;
            headBody[i].t = headBody[i].t * keep + neck[i].t * (1.0 - keep);
            headBody[i].z = headBody[i].z * keep + neck[i].z * (1.0 - keep);
        }
    }

    std::vector<Vec3> joints;
    joints.reserve(32);
    for (const auto& p : headBody) joints.push_back(toWorld(p, frame));

    // Four coarse leg chains, three joints each. They are kept for topology and
    // visualization, but posture scoring can ignore them just like the paper's
    // head/trunk transfer step does.
    std::vector<LocalPoint> low;
    low.reserve(local.size());
    const double lowCut = zLow + height * 0.42;
    for (const auto& p : local) {
        if (p.z <= lowCut) low.push_back(p);
    }

    const std::array<LocalPoint, 4> initialLegCenters{{
        {sMin + length * 0.28, tMin + width * 0.28, zLow},
        {sMin + length * 0.28, tMin + width * 0.72, zLow},
        {sMin + length * 0.70, tMin + width * 0.28, zLow},
        {sMin + length * 0.70, tMin + width * 0.72, zLow}
    }};
    std::array<LocalPoint, 4> centers = initialLegCenters;
    std::array<std::vector<int>, 4> groups;
    if (low.size() > 80) {
        for (int iter = 0; iter < 10; ++iter) {
            for (auto& g : groups) g.clear();
            for (int i = 0; i < static_cast<int>(low.size()); ++i) {
                int best = 0;
                double bestD = std::numeric_limits<double>::infinity();
                for (int k = 0; k < 4; ++k) {
                    const double ds = low[static_cast<std::size_t>(i)].s - centers[static_cast<std::size_t>(k)].s;
                    const double dt = low[static_cast<std::size_t>(i)].t - centers[static_cast<std::size_t>(k)].t;
                    const double d = ds * ds + dt * dt * 1.8;
                    if (d < bestD) {
                        bestD = d;
                        best = k;
                    }
                }
                groups[static_cast<std::size_t>(best)].push_back(i);
            }
            for (int k = 0; k < 4; ++k) {
                const auto& g = groups[static_cast<std::size_t>(k)];
                if (g.size() < 15) continue;
                std::vector<double> gs, gt, gz;
                for (int id : g) {
                    const auto& p = low[static_cast<std::size_t>(id)];
                    gs.push_back(p.s);
                    gt.push_back(p.t);
                    gz.push_back(p.z);
                }
                centers[static_cast<std::size_t>(k)] = {percentile(gs, 0.50), percentile(gt, 0.50), percentile(gz, 0.50)};
            }
        }
    }

    for (int k = 0; k < 4; ++k) {
        const auto& g = groups[static_cast<std::size_t>(k)];
        std::vector<double> gs, gt, gz;
        for (int id : g) {
            const auto& p = low[static_cast<std::size_t>(id)];
            gs.push_back(p.s);
            gt.push_back(p.t);
            gz.push_back(p.z);
        }
        LocalPoint foot = centers[static_cast<std::size_t>(k)];
        if (!gz.empty()) {
            foot = {percentile(gs, 0.50), percentile(gt, 0.50), percentile(gz, 0.08)};
        }
        auto nearest = std::min_element(headBody.begin() + 3, headBody.end(), [&](const LocalPoint& a, const LocalPoint& b) {
            const double ad = (a.s - foot.s) * (a.s - foot.s) + (a.t - foot.t) * (a.t - foot.t);
            const double bd = (b.s - foot.s) * (b.s - foot.s) + (b.t - foot.t) * (b.t - foot.t);
            return ad < bd;
        });
        const LocalPoint root = nearest == headBody.end() ? headBody.back() : *nearest;
        const LocalPoint shoulder{root.s, root.t, root.z - height * 0.22};
        joints.push_back(toWorld(shoulder, frame));
        joints.push_back(toWorld({(shoulder.s + foot.s) * 0.5, (shoulder.t + foot.t) * 0.5, (shoulder.z + foot.z) * 0.5}, frame));
        joints.push_back(toWorld(foot, frame));
    }

    if (joints.size() > 32) joints.resize(32);
    return joints;
}

static std::vector<Vec3> sortedByLocalS(const std::vector<Vec3>& points, const PigFrame& frame, bool ascending = true) {
    std::vector<Vec3> out = points;
    std::sort(out.begin(), out.end(), [&](const Vec3& a, const Vec3& b) {
        const double sa = toLocal(a, frame).s;
        const double sb = toLocal(b, frame).s;
        return ascending ? sa < sb : sa > sb;
    });
    return out;
}

static std::vector<Vec3> sortedByZ(const std::vector<Vec3>& points, bool ascending = true) {
    std::vector<Vec3> out = points;
    std::sort(out.begin(), out.end(), [&](const Vec3& a, const Vec3& b) {
        return ascending ? a.z < b.z : a.z > b.z;
    });
    return out;
}

static std::vector<Vec3> fallbackLowCloudLeg(const std::vector<Vec3>& source,
                                             const PigFrame& frame,
                                             double sCenter,
                                             double tCenter,
                                             int wanted) {
    std::vector<LocalPoint> local;
    std::vector<double> zs;
    local.reserve(source.size());
    zs.reserve(source.size());
    for (const auto& p : source) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        zs.push_back(q.z);
    }
    const double zCut = percentile(zs, 0.28);
    std::vector<std::pair<double, Vec3>> candidates;
    for (std::size_t i = 0; i < source.size(); ++i) {
        if (local[i].z > zCut) continue;
        const double ds = local[i].s - sCenter;
        const double dt = local[i].t - tCenter;
        candidates.push_back({ds * ds + dt * dt, source[i]});
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Vec3> leg;
    for (std::size_t i = 0; i < candidates.size() && i < 80; ++i) leg.push_back(candidates[i].second);
    if (leg.empty()) return {};
    return resampleOrderedPoints(sortedByZ(leg, true), wanted);
}

static std::vector<Vec3> sampleLocalBandByS(const std::vector<Vec3>& points,
                                            const PigFrame& frame,
                                            int count) {
    if (points.empty() || count <= 0) return {};
    std::vector<LocalPoint> local;
    local.reserve(points.size());
    std::vector<double> ss;
    ss.reserve(points.size());
    for (const auto& p : points) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        ss.push_back(q.s);
    }
    const double s0 = percentile(ss, 0.02);
    const double s1 = percentile(ss, 0.98);
    const double span = std::max(s1 - s0, 1e-9);
    std::vector<Vec3> out;
    out.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const double a = count == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(count - 1);
        const double target = s0 * (1.0 - a) + s1 * a;
        double window = span / std::max(2.0 * static_cast<double>(count), 1.0);
        std::vector<double> bs, bt, bz;
        for (int attempt = 0; attempt < 4; ++attempt) {
            bs.clear();
            bt.clear();
            bz.clear();
            for (const auto& q : local) {
                if (std::abs(q.s - target) <= window) {
                    bs.push_back(q.s);
                    bt.push_back(q.t);
                    bz.push_back(q.z);
                }
            }
            if (bs.size() >= 4 || window >= span * 0.35) break;
            window *= 1.6;
        }
        if (bs.empty()) {
            const auto nearest = std::min_element(local.begin(), local.end(), [&](const LocalPoint& a, const LocalPoint& b) {
                return std::abs(a.s - target) < std::abs(b.s - target);
            });
            out.push_back(toWorld(*nearest, frame));
        } else {
            out.push_back(toWorld({
                percentile(bs, 0.50),
                (percentile(bt, 0.15) + percentile(bt, 0.85)) * 0.5,
                percentile(bz, 0.58)
            }, frame));
        }
    }
    return out;
}

static std::vector<Vec3> samplePaperL1Joints(const std::vector<Vec3>& sourceInput,
                                            const std::vector<Vec3>& skeletonInput) {
    if (skeletonInput.empty()) return {};
    const PigFrame frame = computePigFrame(sourceInput.empty() ? skeletonInput : sourceInput);

    std::vector<double> ss, ts, zs;
    ss.reserve(skeletonInput.size());
    ts.reserve(skeletonInput.size());
    zs.reserve(skeletonInput.size());
    std::vector<LocalPoint> local;
    local.reserve(skeletonInput.size());
    for (const auto& p : skeletonInput) {
        const auto q = toLocal(p, frame);
        local.push_back(q);
        ss.push_back(q.s);
        ts.push_back(q.t);
        zs.push_back(q.z);
    }
    const double s05 = percentile(ss, 0.05);
    const double s78 = percentile(ss, 0.78);
    const double sMid = percentile(ss, 0.50);
    const double tMid = percentile(ts, 0.50);
    const double t05 = percentile(ts, 0.05);
    const double t95 = percentile(ts, 0.95);
    const double width = std::max(t95 - t05, 1e-9);
    const double zLow = percentile(zs, 0.05);
    const double zHigh = percentile(zs, 0.95);
    const double height = std::max(zHigh - zLow, 1e-9);
    const double lowCut = zLow + height * 0.40;
    const double centerBand = width * 0.34;

    std::vector<Vec3> body;
    std::vector<Vec3> head;
    std::array<std::vector<Vec3>, 4> legs;
    for (std::size_t i = 0; i < skeletonInput.size(); ++i) {
        const auto& q = local[i];
        const Vec3& p = skeletonInput[i];
        if (q.z < lowCut) {
            const int front = q.s >= sMid ? 1 : 0;
            const int side = q.t >= tMid ? 1 : 0;
            legs[static_cast<std::size_t>(front * 2 + side)].push_back(p);
        } else if (std::abs(q.t - tMid) <= centerBand && q.s >= s78) {
            head.push_back(p);
        } else if (std::abs(q.t - tMid) <= centerBand && q.s >= s05 && q.s < s78) {
            body.push_back(p);
        }
    }

    if (body.size() < 3) {
        body = skeletonInput;
        body.erase(std::remove_if(body.begin(), body.end(), [&](const Vec3& p) {
            const auto q = toLocal(p, frame);
            return q.z < lowCut || q.s >= s78 || std::abs(q.t - tMid) > width * 0.58;
        }), body.end());
    }
    if (head.size() < 2) {
        head = skeletonInput;
        head.erase(std::remove_if(head.begin(), head.end(), [&](const Vec3& p) {
            const auto q = toLocal(p, frame);
            return q.s < s78 || q.z < lowCut || std::abs(q.t - tMid) > width * 0.65;
        }), head.end());
    }

    std::vector<Vec3> joints;
    const auto body7 = sampleLocalBandByS(body, frame, 7);
    const auto head3 = sampleLocalBandByS(head, frame, 3);
    joints.insert(joints.end(), body7.begin(), body7.end());
    joints.insert(joints.end(), head3.begin(), head3.end());

    const std::array<std::pair<double, double>, 4> fallbackCenters{{
        {percentile(ss, 0.25), percentile(ts, 0.25)},
        {percentile(ss, 0.25), percentile(ts, 0.75)},
        {percentile(ss, 0.75), percentile(ts, 0.25)},
        {percentile(ss, 0.75), percentile(ts, 0.75)}
    }};
    for (int k = 0; k < 4; ++k) {
        auto leg = resampleOrderedPoints(sortedByZ(legs[static_cast<std::size_t>(k)], true), 3);
        if (leg.size() < 3) {
            leg = fallbackLowCloudLeg(sourceInput, frame, fallbackCenters[static_cast<std::size_t>(k)].first,
                                      fallbackCenters[static_cast<std::size_t>(k)].second, 3);
        }
        joints.insert(joints.end(), leg.begin(), leg.end());
    }

    if (static_cast<int>(joints.size()) != 22) {
        return samplePrincipalJoints(skeletonInput, 22);
    }
    return joints;
}

static int inferOrderedTrunkCount(const std::vector<Vec3>& skeleton) {
    if (skeleton.size() < 20) return static_cast<int>(skeleton.size());
    std::vector<double> steps;
    steps.reserve(skeleton.size() - 1);
    for (std::size_t i = 1; i < skeleton.size(); ++i) steps.push_back(norm(skeleton[i] - skeleton[i - 1]));
    std::vector<double> prefixSteps(steps.begin(), steps.begin() + std::min<std::size_t>(steps.size(), 32));
    const double medStep = percentile(prefixSteps, 0.50);
    std::vector<double> zs;
    zs.reserve(skeleton.size());
    for (const auto& p : skeleton) zs.push_back(p.z);
    for (std::size_t i = 18; i + 1 < skeleton.size(); ++i) {
        if (steps[i] > std::max(medStep * 3.0, 0.10)) return static_cast<int>(i + 1);
        std::vector<double> prefixZ(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(i + 1));
        if (skeleton[i + 1].z < percentile(prefixZ, 0.25) - 0.05 && steps[i] > std::max(medStep * 1.8, 0.06)) {
            return static_cast<int>(i + 1);
        }
    }
    return static_cast<int>(skeleton.size());
}

static std::vector<Vec3> extractPaperL1TopologySkeleton(const std::vector<Vec3>& input, const Options& opt) {
    const auto rawL1 = extractL1MedianSkeleton(input, opt);
    if (rawL1.empty()) return {};

    // The paper normalizes the variable L1 skeleton into six anatomical chains:
    // head, body, two front legs and two hind legs. Here the L1 point set is
    // used as a skeleton candidate, but the ordered topology is fitted on the
    // density-balanced original cloud. Re-curving the sparse L1 points directly
    // overreacts to uneven head/leg sampling and bends away from the medial axis.
    auto ordered = extractCurveSkeleton(input, opt);
    if (ordered.size() < 16) ordered = extractCurveSkeleton(rawL1, opt);
    if (ordered.empty()) return rawL1;

    const int trunkN = std::clamp(inferOrderedTrunkCount(ordered), 2, static_cast<int>(ordered.size()));
    std::vector<Vec3> trunk(ordered.begin(), ordered.begin() + trunkN);
    auto trunk10 = resampleOrderedPoints(trunk, 10);

    std::vector<std::vector<Vec3>> legSegments;
    for (std::size_t i = static_cast<std::size_t>(trunkN); i < ordered.size(); i += 6) {
        const std::size_t end = std::min(ordered.size(), i + 6);
        if (end > i + 1) legSegments.emplace_back(ordered.begin() + static_cast<std::ptrdiff_t>(i),
                                                  ordered.begin() + static_cast<std::ptrdiff_t>(end));
    }

    const PigFrame frame = computePigFrame(input.empty() ? rawL1 : input);
    std::sort(legSegments.begin(), legSegments.end(), [&](const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
        const auto ca = toLocal(centroid(a), frame);
        const auto cb = toLocal(centroid(b), frame);
        if ((ca.s < 0.0) != (cb.s < 0.0)) return ca.s < cb.s;
        return ca.t < cb.t;
    });

    std::vector<Vec3> normalized;
    normalized.reserve(22);
    normalized.insert(normalized.end(), trunk10.begin(), trunk10.end());
    for (auto& leg : legSegments) {
        auto leg3 = resampleOrderedPoints(leg, 3);
        normalized.insert(normalized.end(), leg3.begin(), leg3.end());
        if (normalized.size() >= 22) break;
    }

    if (normalized.size() < 22) {
        std::vector<double> ss, ts;
        for (const auto& p : input) {
            const auto q = toLocal(p, frame);
            ss.push_back(q.s);
            ts.push_back(q.t);
        }
        const std::array<std::pair<double, double>, 4> centers{{
            {percentile(ss, 0.25), percentile(ts, 0.25)},
            {percentile(ss, 0.25), percentile(ts, 0.75)},
            {percentile(ss, 0.75), percentile(ts, 0.25)},
            {percentile(ss, 0.75), percentile(ts, 0.75)}
        }};
        for (int k = 0; normalized.size() < 22 && k < 4; ++k) {
            auto leg = fallbackLowCloudLeg(input, frame, centers[static_cast<std::size_t>(k)].first,
                                           centers[static_cast<std::size_t>(k)].second, 3);
            normalized.insert(normalized.end(), leg.begin(), leg.end());
        }
    }
    if (normalized.size() > 22) normalized.resize(22);
    return normalized.size() == 22 ? normalized : rawL1;
}

static fs::path outputPathFor(const fs::path& inputFile, const Options& opt, const std::string& suffix) {
    const std::string stem = inputFile.stem().string();
    if (opt.output.has_value()) {
        return *opt.output / (stem + suffix);
    }
    return inputFile.parent_path() / (stem + suffix);
}

int main(int argc, char** argv) {
    try {
        const Options opt = parseArgs(argc, argv);
        const auto files = collectInputs(opt.input);
        if (files.empty()) {
            std::cerr << "No input point files found under " << opt.input << "\n";
            return 2;
        }

        std::cout << "Found " << files.size() << " point files.\n";
        int ok = 0;
        for (const auto& file : files) {
            const auto start = std::chrono::steady_clock::now();
            const auto points = loadPointCloud(file);
            std::vector<Vec3> skeleton;
            std::vector<Vec3> joints;
            if (opt.method == "l1") {
                skeleton = extractL1MedianSkeleton(points, opt);
            } else if (opt.method == "paper-l1-improved") {
                skeleton = extractDensityWeightedL1Skeleton(points, opt);
                joints = samplePaperL1Joints(points, skeleton);
            } else if (opt.method == "paper-l1") {
                skeleton = extractPaperL1TopologySkeleton(points, opt);
                joints = skeleton.size() == 22 ? skeleton : samplePaperL1Joints(points, skeleton);
            } else if (opt.method == "paper-std32") {
                skeleton = extractPaperStd32Skeleton(points, opt);
                joints = skeleton;
            } else if (opt.method == "slice") {
                skeleton = extractSliceSkeleton(points, opt);
            } else if (opt.method == "curve") {
                skeleton = extractCurveSkeleton(points, opt);
            } else {
                throw std::runtime_error("Unknown method: " + opt.method);
            }
            if (joints.empty()) joints = samplePrincipalJoints(skeleton, opt.joints);

            writePointCloud(outputPathFor(file, opt, "_skeleton.txt"), skeleton);
            if (opt.method == "paper-std32") {
                writePointCloud(outputPathFor(file, opt, "_joints32.txt"), joints);
            } else {
                writePointCloud(outputPathFor(file, opt, "_joints22.txt"), joints);
            }

            const auto end = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(end - start).count();
            std::cout << "[" << (++ok) << "/" << files.size() << "] "
                      << file.filename().string()
                      << " input=" << points.size()
                      << " skeleton=" << skeleton.size()
                      << " time=" << std::fixed << std::setprecision(2) << seconds << "s\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
