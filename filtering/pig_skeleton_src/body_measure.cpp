#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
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

struct Options {
    fs::path input = R"(E:\PTv3_300_4leg_4ear_pca_aligned)";
    fs::path output = R"(E:\PTv3_300_4leg_4ear_body_measure)";
    int bins = 96;
    int curveSamples = 160;
    int maxPreviewPoints = 9000;
};

struct Slice {
    Vec3 ridge;
    double width = 0.0;
    double height = 0.0;
    int count = 0;
    bool valid = false;
};

struct MeasureResult {
    std::string id;
    double bodyLength = 0.0;
    double chordLength = 0.0;
    double xTail = 0.0;
    double xHead = 0.0;
    int sliceCount = 0;
    int tailSlice = 0;
    int headSlice = 0;
    std::vector<Vec3> ridge;
    std::vector<Vec3> keypointsHeadToTail;
    std::vector<Vec3> splineTailToHead;
};

static void printUsage() {
    std::cout
        << "Usage: pig_body_measure [options]\n"
        << "  --input <dir-or-file>   PCA-aligned dataset root or one point file\n"
        << "  --output <dir>          Output directory\n"
        << "  --bins <n>              X-axis slices for dorsal ridge, default 96\n"
        << "  --curve-samples <n>     Dense spline samples, default 160\n";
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
            opt.output = needValue(arg);
        } else if (arg == "--bins") {
            opt.bins = std::stoi(needValue(arg));
        } else if (arg == "--curve-samples") {
            opt.curveSamples = std::stoi(needValue(arg));
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    opt.bins = std::clamp(opt.bins, 32, 180);
    opt.curveSamples = std::clamp(opt.curveSamples, 32, 400);
    return opt;
}

static double dist(const Vec3& a, const Vec3& b) {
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

static std::vector<Vec3> loadPointCloud(const fs::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("Cannot open input file: " + file.string());
    std::vector<Vec3> points;
    points.reserve(70000);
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
        if (fs::exists(candidate)) files.push_back(candidate);
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return std::stoi(a.stem().string()) < std::stoi(b.stem().string());
    });
    return files;
}

static void smoothRidge(std::vector<Vec3>& ridge, int radius) {
    if (ridge.size() < 5) return;
    std::vector<Vec3> out = ridge;
    const double sigma = std::max(1.0, static_cast<double>(radius) * 0.55);
    for (std::size_t i = 0; i < ridge.size(); ++i) {
        const std::size_t begin = i < static_cast<std::size_t>(radius) ? 0 : i - static_cast<std::size_t>(radius);
        const std::size_t end = std::min(ridge.size() - 1, i + static_cast<std::size_t>(radius));
        Vec3 acc;
        double sw = 0.0;
        for (std::size_t j = begin; j <= end; ++j) {
            const double d = static_cast<double>(j > i ? j - i : i - j);
            const double w = std::exp(-0.5 * (d / sigma) * (d / sigma));
            acc = acc + ridge[j] * w;
            sw += w;
        }
        out[i] = acc / std::max(sw, 1e-9);
    }
    ridge.swap(out);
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
    for (std::size_t i = 1; i < points.size(); ++i) arc[i] = arc[i - 1] + dist(points[i - 1], points[i]);
    const double total = std::max(arc.back(), 1e-9);

    std::vector<Vec3> out;
    out.reserve(static_cast<std::size_t>(count));
    std::size_t j = 1;
    for (int i = 0; i < count; ++i) {
        const double target = total * (count == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(count - 1));
        while (j + 1 < arc.size() && arc[j] < target) ++j;
        const double span = std::max(arc[j] - arc[j - 1], 1e-9);
        const double a = std::clamp((target - arc[j - 1]) / span, 0.0, 1.0);
        out.push_back(points[j - 1] * (1.0 - a) + points[j] * a);
    }
    return out;
}

static std::vector<Vec3> catmullRomSplineByKeypoints(const std::vector<Vec3>& keyTailToHead, int samples) {
    if (keyTailToHead.size() < 2) return keyTailToHead;
    std::vector<Vec3> dense;
    dense.reserve(static_cast<std::size_t>(samples));
    const int segments = static_cast<int>(keyTailToHead.size()) - 1;
    for (int i = 0; i < samples; ++i) {
        const double u = (samples == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(samples - 1)) * segments;
        const int seg = std::min(static_cast<int>(std::floor(u)), segments - 1);
        const double t = u - static_cast<double>(seg);
        const Vec3& p0 = keyTailToHead[static_cast<std::size_t>(std::max(seg - 1, 0))];
        const Vec3& p1 = keyTailToHead[static_cast<std::size_t>(seg)];
        const Vec3& p2 = keyTailToHead[static_cast<std::size_t>(seg + 1)];
        const Vec3& p3 = keyTailToHead[static_cast<std::size_t>(std::min(seg + 2, segments))];
        dense.push_back(catmullRom(p0, p1, p2, p3, t));
    }
    return dense;
}

static double polylineLength(const std::vector<Vec3>& curve) {
    double total = 0.0;
    for (std::size_t i = 1; i < curve.size(); ++i) total += dist(curve[i - 1], curve[i]);
    return total;
}

static int firstStableSlice(const std::vector<Slice>& slices, double countThreshold, double widthThreshold) {
    int run = 0;
    for (int i = 0; i < static_cast<int>(slices.size()); ++i) {
        const bool stable = slices[static_cast<std::size_t>(i)].valid
            && slices[static_cast<std::size_t>(i)].count >= countThreshold
            && slices[static_cast<std::size_t>(i)].width >= widthThreshold;
        run = stable ? run + 1 : 0;
        if (run >= 3) return i - 2;
    }
    return 0;
}

static int lastStableSlice(const std::vector<Slice>& slices, double countThreshold) {
    int run = 0;
    for (int i = static_cast<int>(slices.size()) - 1; i >= 0; --i) {
        const bool stable = slices[static_cast<std::size_t>(i)].valid
            && slices[static_cast<std::size_t>(i)].count >= countThreshold;
        run = stable ? run + 1 : 0;
        if (run >= 3) return i + 2;
    }
    return static_cast<int>(slices.size()) - 1;
}

static MeasureResult measureBodyLength(const std::vector<Vec3>& points, const std::string& id, const Options& opt) {
    if (points.size() < 100) throw std::runtime_error("Too few points in " + id);

    std::vector<double> xs, ys, zs;
    xs.reserve(points.size());
    ys.reserve(points.size());
    zs.reserve(points.size());
    for (const auto& p : points) {
        xs.push_back(p.x);
        ys.push_back(p.y);
        zs.push_back(p.z);
    }

    const double xMin = percentile(xs, 0.005);
    const double xMax = percentile(xs, 0.995);
    const double y02 = percentile(ys, 0.02);
    const double y98 = percentile(ys, 0.98);
    const double z02 = percentile(zs, 0.02);
    const double z98 = percentile(zs, 0.98);
    const double widthGlobal = std::max(y98 - y02, 1e-6);
    const double heightGlobal = std::max(z98 - z02, 1e-6);
    const double binW = std::max((xMax - xMin) / static_cast<double>(opt.bins), 1e-9);

    std::vector<std::vector<int>> byBin(static_cast<std::size_t>(opt.bins));
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        const double x = points[static_cast<std::size_t>(i)].x;
        if (x < xMin || x > xMax) continue;
        int b = static_cast<int>((x - xMin) / binW);
        b = std::clamp(b, 0, opt.bins - 1);
        byBin[static_cast<std::size_t>(b)].push_back(i);
    }

    std::vector<Slice> slices(static_cast<std::size_t>(opt.bins));
    for (int b = 0; b < opt.bins; ++b) {
        const auto& ids = byBin[static_cast<std::size_t>(b)];
        if (ids.size() < 20) continue;
        std::vector<double> sy, sz;
        sy.reserve(ids.size());
        sz.reserve(ids.size());
        for (int idp : ids) {
            sy.push_back(points[static_cast<std::size_t>(idp)].y);
            sz.push_back(points[static_cast<std::size_t>(idp)].z);
        }
        const double yMed = percentile(sy, 0.50);
        const double y10 = percentile(sy, 0.10);
        const double y90 = percentile(sy, 0.90);
        const double z10 = percentile(sz, 0.10);
        const double z95 = percentile(sz, 0.95);
        const double localWidth = std::max(y90 - y10, 1e-6);
        const double localHeight = std::max(z95 - z10, 1e-6);
        const double centerHalfWidth = std::max(localWidth * 0.25, widthGlobal * 0.055);

        std::vector<double> dorsalY, dorsalZ;
        for (int idp : ids) {
            const auto& p = points[static_cast<std::size_t>(idp)];
            if (std::abs(p.y - yMed) <= centerHalfWidth && p.z >= z02 + heightGlobal * 0.38) {
                dorsalY.push_back(p.y);
                dorsalZ.push_back(p.z);
            }
        }
        if (dorsalZ.size() < 8) {
            for (int idp : ids) {
                const auto& p = points[static_cast<std::size_t>(idp)];
                if (p.z >= z02 + heightGlobal * 0.45) {
                    dorsalY.push_back(p.y);
                    dorsalZ.push_back(p.z);
                }
            }
        }
        if (dorsalZ.size() < 8) continue;

        slices[static_cast<std::size_t>(b)].ridge = {
            xMin + (static_cast<double>(b) + 0.5) * binW,
            percentile(dorsalY, 0.50),
            percentile(dorsalZ, 0.86)
        };
        slices[static_cast<std::size_t>(b)].width = localWidth;
        slices[static_cast<std::size_t>(b)].height = localHeight;
        slices[static_cast<std::size_t>(b)].count = static_cast<int>(ids.size());
        slices[static_cast<std::size_t>(b)].valid = true;
    }

    std::vector<double> counts;
    std::vector<double> widths;
    for (const auto& s : slices) {
        if (!s.valid) continue;
        counts.push_back(static_cast<double>(s.count));
        widths.push_back(s.width);
    }
    if (counts.size() < 12) throw std::runtime_error("Cannot build dorsal ridge for " + id);

    const double countStable = std::max(percentile(counts, 0.55) * 0.24, 25.0);
    const double countHead = std::max(percentile(counts, 0.55) * 0.12, 18.0);
    const double widthStable = std::max(percentile(widths, 0.55) * 0.34, widthGlobal * 0.10);
    const int tailIdx = std::clamp(firstStableSlice(slices, countStable, widthStable), 0, opt.bins - 1);
    const int headIdx = std::clamp(lastStableSlice(slices, countHead), tailIdx + 3, opt.bins - 1);

    std::vector<Vec3> ridge;
    for (int i = tailIdx; i <= headIdx; ++i) {
        const auto& s = slices[static_cast<std::size_t>(i)];
        if (s.valid) ridge.push_back(s.ridge);
    }
    if (ridge.size() < 8) {
        ridge.clear();
        for (const auto& s : slices) {
            if (s.valid) ridge.push_back(s.ridge);
        }
    }
    std::sort(ridge.begin(), ridge.end(), [](const Vec3& a, const Vec3& b) { return a.x < b.x; });
    smoothRidge(ridge, 3);
    smoothRidge(ridge, 4);

    const auto keyTailToHead = resampleByArc(ridge, 8);
    auto spline = catmullRomSplineByKeypoints(keyTailToHead, opt.curveSamples);
    smoothRidge(spline, 2);

    std::vector<Vec3> keyHeadToTail = keyTailToHead;
    std::reverse(keyHeadToTail.begin(), keyHeadToTail.end());

    MeasureResult result;
    result.id = id;
    result.bodyLength = polylineLength(spline);
    result.chordLength = dist(keyTailToHead.front(), keyTailToHead.back());
    result.xTail = keyTailToHead.front().x;
    result.xHead = keyTailToHead.back().x;
    result.sliceCount = static_cast<int>(ridge.size());
    result.tailSlice = tailIdx;
    result.headSlice = headIdx;
    result.ridge = std::move(ridge);
    result.keypointsHeadToTail = std::move(keyHeadToTail);
    result.splineTailToHead = std::move(spline);
    return result;
}

static void writeCurve(const fs::path& file, const std::vector<Vec3>& curve) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << std::fixed << std::setprecision(8);
    for (const auto& p : curve) out << p.x << ' ' << p.y << ' ' << p.z << '\n';
}

static void writeKeypoints(const fs::path& file, const MeasureResult& result) {
    fs::create_directories(file.parent_path());
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << "label x y z\n" << std::fixed << std::setprecision(8);
    for (std::size_t i = 0; i < result.keypointsHeadToTail.size(); ++i) {
        out << 'B' << (i + 1) << ' '
            << result.keypointsHeadToTail[i].x << ' '
            << result.keypointsHeadToTail[i].y << ' '
            << result.keypointsHeadToTail[i].z << '\n';
    }
}

static std::vector<Vec3> previewPoints(const std::vector<Vec3>& points, int maxPoints) {
    if (maxPoints <= 0 || static_cast<int>(points.size()) <= maxPoints) return points;
    std::vector<Vec3> out;
    out.reserve(static_cast<std::size_t>(maxPoints));
    const double step = static_cast<double>(points.size()) / static_cast<double>(maxPoints);
    for (int i = 0; i < maxPoints; ++i) {
        out.push_back(points[static_cast<std::size_t>(std::floor(i * step))]);
    }
    return out;
}

static void writeSvg(const fs::path& file, const std::vector<Vec3>& points, const MeasureResult& result) {
    fs::create_directories(file.parent_path());
    const auto pv = previewPoints(points, 9000);
    std::vector<double> xs, zs;
    xs.reserve(points.size() + result.splineTailToHead.size());
    zs.reserve(points.size() + result.splineTailToHead.size());
    for (const auto& p : points) {
        xs.push_back(p.x);
        zs.push_back(p.z);
    }
    for (const auto& p : result.splineTailToHead) {
        xs.push_back(p.x);
        zs.push_back(p.z);
    }
    const double xmin = percentile(xs, 0.005);
    const double xmax = percentile(xs, 0.995);
    const double zmin = percentile(zs, 0.005);
    const double zmax = percentile(zs, 0.995);
    const double w = 1200.0;
    const double h = 430.0;
    const double pad = 34.0;
    auto sx = [&](double x) {
        return pad + (x - xmin) / std::max(xmax - xmin, 1e-9) * (w - pad * 2.0);
    };
    auto sy = [&](double z) {
        return h - pad - (z - zmin) / std::max(zmax - zmin, 1e-9) * (h - pad * 2.0);
    };

    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: " + file.string());
    out << std::fixed << std::setprecision(2);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << w << "\" height=\"" << h
        << "\" viewBox=\"0 0 " << w << ' ' << h << "\">\n";
    out << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n";
    out << "<text x=\"18\" y=\"24\" font-family=\"Arial\" font-size=\"18\" font-weight=\"700\">"
        << "Sample " << result.id << " body length = " << std::setprecision(4) << result.bodyLength
        << " m</text>\n" << std::setprecision(2);
    for (const auto& p : pv) {
        out << "<circle cx=\"" << sx(p.x) << "\" cy=\"" << sy(p.z)
            << "\" r=\"0.55\" fill=\"#777\" opacity=\"0.18\"/>\n";
    }
    out << "<polyline fill=\"none\" stroke=\"#d7191c\" stroke-width=\"4\" stroke-linecap=\"round\" stroke-linejoin=\"round\" points=\"";
    for (const auto& p : result.splineTailToHead) out << sx(p.x) << ',' << sy(p.z) << ' ';
    out << "\"/>\n";
    static const std::array<const char*, 8> labels{{"B8", "B7", "B6", "B5", "B4", "B3", "B2", "B1"}};
    std::vector<Vec3> keyTailToHead = result.keypointsHeadToTail;
    std::reverse(keyTailToHead.begin(), keyTailToHead.end());
    for (std::size_t i = 0; i < keyTailToHead.size(); ++i) {
        const auto& p = keyTailToHead[i];
        out << "<circle cx=\"" << sx(p.x) << "\" cy=\"" << sy(p.z)
            << "\" r=\"5\" fill=\"#1565c0\" stroke=\"white\" stroke-width=\"1.5\"/>\n";
        out << "<text x=\"" << (sx(p.x) + 7.0) << "\" y=\"" << (sy(p.z) - 7.0)
            << "\" font-family=\"Arial\" font-size=\"13\" fill=\"#1565c0\">" << labels[i] << "</text>\n";
    }
    out << "<text x=\"18\" y=\"" << (h - 13.0)
        << "\" font-family=\"Arial\" font-size=\"13\" fill=\"#555\">gray: cloud, red: fitted body-length spline, blue: B1-B8 keypoints; +X head direction</text>\n";
    out << "</svg>\n";
}

static fs::path sampleOutputDir(const Options& opt, const std::string& id) {
    return opt.output / id;
}

int main(int argc, char** argv) {
    try {
        const Options opt = parseArgs(argc, argv);
        const auto files = collectInputs(opt.input);
        if (files.empty()) {
            std::cerr << "No input point files found under " << opt.input << "\n";
            return 2;
        }

        fs::create_directories(opt.output);
        std::ofstream summary(opt.output / "body_length_measurements.csv");
        if (!summary) throw std::runtime_error("Cannot open summary csv.");
        summary << "id,body_length_m,chord_length_m,x_tail,x_head,slice_count,tail_slice,head_slice\n";

        std::cout << "Found " << files.size() << " PCA-aligned point files.\n";
        int ok = 0;
        for (const auto& file : files) {
            const auto start = std::chrono::steady_clock::now();
            const auto id = file.stem().string();
            const auto points = loadPointCloud(file);
            const auto result = measureBodyLength(points, id, opt);
            const auto outDir = sampleOutputDir(opt, id);

            writeKeypoints(outDir / (id + "_body_length_keypoints_B1_B8.txt"), result);
            writeCurve(outDir / (id + "_body_length_ridge.txt"), result.ridge);
            writeCurve(outDir / (id + "_body_length_spline.txt"), result.splineTailToHead);
            writeSvg(outDir / (id + "_body_length_side.svg"), points, result);

            summary << id << ','
                << std::fixed << std::setprecision(8) << result.bodyLength << ','
                << result.chordLength << ','
                << result.xTail << ','
                << result.xHead << ','
                << result.sliceCount << ','
                << result.tailSlice << ','
                << result.headSlice << '\n';

            const auto end = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(end - start).count();
            std::cout << "[" << (++ok) << "/" << files.size() << "] "
                      << id << " length=" << std::fixed << std::setprecision(4) << result.bodyLength
                      << "m points=" << points.size()
                      << " time=" << std::setprecision(2) << seconds << "s\n";
        }
        std::cout << "Wrote body length outputs: " << opt.output << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
