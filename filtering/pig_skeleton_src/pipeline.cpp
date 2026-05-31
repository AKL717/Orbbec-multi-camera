#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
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
    Vec3& operator+=(const Vec3& o) {
        x += o.x; y += o.y; z += o.z;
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

static Vec3 normalized(const Vec3& v) {
    const double n = norm(v);
    return n > 1e-12 ? v / n : Vec3{1.0, 0.0, 0.0};
}

static std::string trimStr(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::size_t lzfDecompress(const unsigned char* in, std::size_t inLen,
                                 unsigned char* out, std::size_t outLen) {
    const unsigned char* ip = in;
    const unsigned char* inEnd = in + inLen;
    unsigned char* op = out;
    unsigned char* outEnd = out + outLen;
    while (ip < inEnd && op < outEnd) {
        unsigned ctrl = *ip++;
        if (ctrl < 32) {
            ctrl++;
            if (ip + ctrl > inEnd) return 0;
            const std::size_t copy = std::min<std::size_t>(ctrl, outEnd - op);
            for (std::size_t k = 0; k < copy; ++k) *op++ = *ip++;
            ip += ctrl - copy;
        } else {
            unsigned len = ctrl >> 5;
            unsigned refOff = (ctrl & 0x1f) << 8;
            if (ip >= inEnd) return 0;
            const unsigned char* ref = op - refOff - 1 - *ip++;
            if (len == 7) {
                if (ip >= inEnd) return 0;
                len += *ip++;
            }
            len += 2;
            if (ref < out) return 0;
            const std::size_t copy = std::min<std::size_t>(len, outEnd - op);
            for (std::size_t k = 0; k < copy; ++k) *op++ = *ref++;
        }
    }
    return static_cast<std::size_t>(op - out);
}

static bool loadPcd(const fs::path& path, std::vector<Vec3>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "[Error] Cannot open input PCD: " << path << "\n";
        return false;
    }

    std::vector<std::string> fields;
    std::vector<std::size_t> sizes;
    std::vector<std::size_t> counts;
    std::vector<char> types;
    std::size_t points = 0;
    std::string dataMode;
    std::string line;

    while (std::getline(in, line)) {
        const std::string t = trimStr(line);
        if (t.empty() || t[0] == '#') continue;
        std::istringstream is(t);
        std::string key;
        is >> key;
        if (key == "FIELDS") { std::string f; while (is >> f) fields.push_back(f); }
        else if (key == "SIZE") { std::size_t v; while (is >> v) sizes.push_back(v); }
        else if (key == "COUNT") { std::size_t v; while (is >> v) counts.push_back(v); }
        else if (key == "TYPE") { char c; while (is >> c) types.push_back(c); }
        else if (key == "POINTS") { is >> points; }
        else if (key == "DATA") { is >> dataMode; break; }
    }

    if (counts.empty()) counts.assign(fields.size(), 1);
    if (fields.size() != sizes.size() || fields.size() != counts.size() || fields.size() != types.size()) {
        std::cerr << "[Error] Invalid PCD header field metadata.\n";
        return false;
    }

    int xi = -1, yi = -1, zi = -1;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (fields[i] == "x") xi = static_cast<int>(i);
        if (fields[i] == "y") yi = static_cast<int>(i);
        if (fields[i] == "z") zi = static_cast<int>(i);
    }
    if (xi < 0 || yi < 0 || zi < 0) {
        std::cerr << "[Error] PCD must contain x y z fields.\n";
        return false;
    }
    for (int idx : {xi, yi, zi}) {
        if (types[static_cast<std::size_t>(idx)] != 'F' || sizes[static_cast<std::size_t>(idx)] != 4) {
            std::cerr << "[Error] x/y/z must be float32.\n";
            return false;
        }
    }

    std::size_t pointStep = 0;
    std::vector<std::size_t> off(fields.size(), 0);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        off[i] = pointStep;
        pointStep += sizes[i] * counts[i];
    }

    out.clear();
    out.reserve(points);

    auto pushXYZ = [&](const unsigned char* p) {
        float xf = 0, yf = 0, zf = 0;
        std::memcpy(&xf, p + off[static_cast<std::size_t>(xi)], 4);
        std::memcpy(&yf, p + off[static_cast<std::size_t>(yi)], 4);
        std::memcpy(&zf, p + off[static_cast<std::size_t>(zi)], 4);
        if (std::isfinite(xf) && std::isfinite(yf) && std::isfinite(zf)) {
            out.emplace_back(xf, yf, zf);
        }
    };

    if (dataMode == "ascii") {
        for (std::size_t i = 0; i < points && std::getline(in, line); ++i) {
            std::istringstream is(line);
            std::vector<float> row(fields.size(), 0.0f);
            for (std::size_t k = 0; k < fields.size(); ++k) is >> row[k];
            const Vec3 p{row[static_cast<std::size_t>(xi)], row[static_cast<std::size_t>(yi)], row[static_cast<std::size_t>(zi)]};
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) out.push_back(p);
        }
    } else if (dataMode == "binary") {
        std::vector<unsigned char> buf(points * pointStep);
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!in) {
            std::cerr << "[Error] Truncated binary PCD.\n";
            return false;
        }
        for (std::size_t i = 0; i < points; ++i) pushXYZ(buf.data() + i * pointStep);
    } else if (dataMode == "binary_compressed") {
        unsigned char hdr[8];
        in.read(reinterpret_cast<char*>(hdr), 8);
        if (!in) {
            std::cerr << "[Error] Missing compressed PCD header.\n";
            return false;
        }
        const std::uint32_t compressedSize =
            static_cast<std::uint32_t>(hdr[0]) |
            (static_cast<std::uint32_t>(hdr[1]) << 8) |
            (static_cast<std::uint32_t>(hdr[2]) << 16) |
            (static_cast<std::uint32_t>(hdr[3]) << 24);
        const std::uint32_t uncompressedSize =
            static_cast<std::uint32_t>(hdr[4]) |
            (static_cast<std::uint32_t>(hdr[5]) << 8) |
            (static_cast<std::uint32_t>(hdr[6]) << 16) |
            (static_cast<std::uint32_t>(hdr[7]) << 24);
        if (uncompressedSize != points * pointStep) {
            std::cerr << "[Error] Compressed PCD size mismatch.\n";
            return false;
        }
        std::vector<unsigned char> comp(compressedSize), dec(uncompressedSize);
        in.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(comp.size()));
        if (!in) {
            std::cerr << "[Error] Truncated compressed PCD payload.\n";
            return false;
        }
        const std::size_t got = lzfDecompress(comp.data(), comp.size(), dec.data(), dec.size());
        if (got != dec.size()) {
            std::cerr << "[Error] LZF decompression failed.\n";
            return false;
        }

        // PCL binary_compressed uses structure-of-arrays layout.
        std::vector<std::size_t> planeOff(fields.size(), 0);
        for (std::size_t i = 1; i < fields.size(); ++i) {
            planeOff[i] = planeOff[i - 1] + sizes[i - 1] * counts[i - 1] * points;
        }
        const std::size_t xStride = sizes[static_cast<std::size_t>(xi)] * counts[static_cast<std::size_t>(xi)];
        const std::size_t yStride = sizes[static_cast<std::size_t>(yi)] * counts[static_cast<std::size_t>(yi)];
        const std::size_t zStride = sizes[static_cast<std::size_t>(zi)] * counts[static_cast<std::size_t>(zi)];
        for (std::size_t i = 0; i < points; ++i) {
            float xf = 0, yf = 0, zf = 0;
            std::memcpy(&xf, dec.data() + planeOff[static_cast<std::size_t>(xi)] + i * xStride, 4);
            std::memcpy(&yf, dec.data() + planeOff[static_cast<std::size_t>(yi)] + i * yStride, 4);
            std::memcpy(&zf, dec.data() + planeOff[static_cast<std::size_t>(zi)] + i * zStride, 4);
            if (std::isfinite(xf) && std::isfinite(yf) && std::isfinite(zf)) out.emplace_back(xf, yf, zf);
        }
    } else {
        std::cerr << "[Error] Unsupported PCD DATA mode: " << dataMode << "\n";
        return false;
    }

    return !out.empty();
}

struct VoxelKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    bool operator==(const VoxelKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& k) const {
        std::size_t h = 1469598103934665603ull;
        auto mix = [&](std::int64_t v) {
            h ^= static_cast<std::size_t>(v + 0x9e3779b97f4a7c15ll);
            h *= 1099511628211ull;
        };
        mix(k.x); mix(k.y); mix(k.z);
        return h;
    }
};

struct Accum {
    Vec3 sum;
    int count = 0;
};

static std::vector<Vec3> voxelDownsample(const std::vector<Vec3>& points, double voxel) {
    if (voxel <= 0.0) return points;
    std::unordered_map<VoxelKey, Accum, VoxelHash> buckets;
    buckets.reserve(points.size());
    for (const auto& p : points) {
        VoxelKey key{
            static_cast<std::int64_t>(std::floor(p.x / voxel)),
            static_cast<std::int64_t>(std::floor(p.y / voxel)),
            static_cast<std::int64_t>(std::floor(p.z / voxel))
        };
        auto& a = buckets[key];
        a.sum += p;
        ++a.count;
    }

    std::vector<Vec3> out;
    out.reserve(buckets.size());
    for (const auto& kv : buckets) out.push_back(kv.second.sum / static_cast<double>(kv.second.count));
    return out;
}

static double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    const std::size_t i = static_cast<std::size_t>(pos);
    const std::size_t j = std::min<std::size_t>(i + 1, v.size() - 1);
    const double t = pos - static_cast<double>(i);
    return v[i] * (1.0 - t) + v[j] * t;
}

static double median(std::vector<double> v) {
    return percentile(std::move(v), 0.5);
}

struct LocalPoint {
    Vec3 p;
    double s = 0.0;
    double t = 0.0;
    double h = 0.0;
    int label = 0; // 0 trunk, 1-4 legs, 5 low/unassigned
};

struct Frame {
    Vec3 origin;
    Vec3 u;
    Vec3 v;
    Vec3 w{0.0, 0.0, 1.0};
};

static Frame computePigFrame(const std::vector<Vec3>& points) {
    Vec3 c;
    for (const auto& p : points) c += p;
    c = c / static_cast<double>(points.size());

    double xx = 0.0, xy = 0.0, yy = 0.0;
    for (const auto& p : points) {
        const double dx = p.x - c.x;
        const double dy = p.y - c.y;
        xx += dx * dx;
        xy += dx * dy;
        yy += dy * dy;
    }
    xx /= static_cast<double>(points.size());
    xy /= static_cast<double>(points.size());
    yy /= static_cast<double>(points.size());

    const double trace = xx + yy;
    const double disc = std::sqrt(std::max(0.0, (xx - yy) * (xx - yy) + 4.0 * xy * xy));
    const double lambda = 0.5 * (trace + disc);
    Vec3 u;
    if (std::abs(xy) > 1e-12) u = normalized({lambda - yy, xy, 0.0});
    else u = (xx >= yy) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    if (u.x < 0.0) u = u * -1.0;

    const Vec3 v{-u.y, u.x, 0.0};
    return {c, u, v, {0.0, 0.0, 1.0}};
}

static std::vector<LocalPoint> toLocal(const std::vector<Vec3>& points, const Frame& f) {
    std::vector<LocalPoint> out;
    out.reserve(points.size());
    for (const auto& p : points) {
        const Vec3 d = p - f.origin;
        out.push_back({p, dot(d, f.u), dot(d, f.v), p.z, 0});
    }
    return out;
}

static Vec3 fromLocal(const Frame& f, double s, double t, double h) {
    return f.origin + f.u * s + f.v * t + Vec3{0.0, 0.0, h - f.origin.z};
}

struct Stats {
    double s01 = 0, s99 = 0;
    double t02 = 0, t98 = 0;
    double z02 = 0, z98 = 0;
    double trunkCut = 0, lowCut = 0;
};

static Stats computeStats(const std::vector<LocalPoint>& pts) {
    std::vector<double> s, t, z;
    s.reserve(pts.size()); t.reserve(pts.size()); z.reserve(pts.size());
    for (const auto& p : pts) {
        s.push_back(p.s);
        t.push_back(p.t);
        z.push_back(p.h);
    }
    Stats st;
    st.s01 = percentile(s, 0.01);
    st.s99 = percentile(s, 0.99);
    st.t02 = percentile(t, 0.02);
    st.t98 = percentile(t, 0.98);
    st.z02 = percentile(z, 0.02);
    st.z98 = percentile(z, 0.98);
    const double height = std::max(1e-6, st.z98 - st.z02);
    st.lowCut = st.z02 + height * 0.45;
    st.trunkCut = st.z02 + height * 0.34;
    return st;
}

static std::array<std::array<double, 2>, 4> initLegCenters(const std::vector<LocalPoint>& lows) {
    std::vector<double> ss, tt;
    ss.reserve(lows.size()); tt.reserve(lows.size());
    for (const auto& p : lows) {
        ss.push_back(p.s);
        tt.push_back(p.t);
    }
    const double s25 = percentile(ss, 0.25);
    const double s75 = percentile(ss, 0.75);
    const double t25 = percentile(tt, 0.25);
    const double t75 = percentile(tt, 0.75);
    return {{{s25, t25}, {s25, t75}, {s75, t25}, {s75, t75}}};
}

static void segmentParts(std::vector<LocalPoint>& pts, const Stats& st) {
    std::vector<LocalPoint> lows;
    lows.reserve(pts.size() / 2);
    for (const auto& p : pts) {
        if (p.h <= st.lowCut && p.s >= st.s01 && p.s <= st.s99) lows.push_back(p);
    }
    if (lows.size() < 1000) {
        for (auto& p : pts) p.label = 0;
        return;
    }

    auto centers = initLegCenters(lows);
    std::vector<int> assign(lows.size(), 0);
    for (int iter = 0; iter < 35; ++iter) {
        for (std::size_t i = 0; i < lows.size(); ++i) {
            double best = std::numeric_limits<double>::infinity();
            int bestK = 0;
            for (int k = 0; k < 4; ++k) {
                const double ds = lows[i].s - centers[static_cast<std::size_t>(k)][0];
                const double dt = lows[i].t - centers[static_cast<std::size_t>(k)][1];
                const double d2 = ds * ds + dt * dt;
                if (d2 < best) {
                    best = d2;
                    bestK = k;
                }
            }
            assign[i] = bestK;
        }

        std::array<double, 4> sumS{0, 0, 0, 0}, sumT{0, 0, 0, 0};
        std::array<int, 4> cnt{0, 0, 0, 0};
        for (std::size_t i = 0; i < lows.size(); ++i) {
            const int k = assign[i];
            sumS[static_cast<std::size_t>(k)] += lows[i].s;
            sumT[static_cast<std::size_t>(k)] += lows[i].t;
            ++cnt[static_cast<std::size_t>(k)];
        }
        for (int k = 0; k < 4; ++k) {
            if (cnt[static_cast<std::size_t>(k)] > 0) {
                centers[static_cast<std::size_t>(k)][0] = sumS[static_cast<std::size_t>(k)] / cnt[static_cast<std::size_t>(k)];
                centers[static_cast<std::size_t>(k)][1] = sumT[static_cast<std::size_t>(k)] / cnt[static_cast<std::size_t>(k)];
            }
        }
    }

    std::array<double, 4> radius{0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 4; ++k) {
        std::vector<double> dist;
        for (std::size_t i = 0; i < lows.size(); ++i) {
            if (assign[i] != k) continue;
            const double ds = lows[i].s - centers[static_cast<std::size_t>(k)][0];
            const double dt = lows[i].t - centers[static_cast<std::size_t>(k)][1];
            dist.push_back(std::sqrt(ds * ds + dt * dt));
        }
        radius[static_cast<std::size_t>(k)] = std::clamp(percentile(dist, 0.82) * 1.35, 0.035, 0.22);
    }

    for (auto& p : pts) {
        p.label = 0;
        if (p.h > st.lowCut) continue;
        double best = std::numeric_limits<double>::infinity();
        int bestK = -1;
        for (int k = 0; k < 4; ++k) {
            const double ds = p.s - centers[static_cast<std::size_t>(k)][0];
            const double dt = p.t - centers[static_cast<std::size_t>(k)][1];
            const double d = std::sqrt(ds * ds + dt * dt);
            if (d < best) {
                best = d;
                bestK = k;
            }
        }
        if (bestK >= 0 && best <= radius[static_cast<std::size_t>(bestK)]) {
            p.label = bestK + 1;
        } else if (p.h <= st.trunkCut) {
            p.label = 5;
        }
    }
}

static std::vector<Vec3> selectLabel(const std::vector<LocalPoint>& pts, int label) {
    std::vector<Vec3> out;
    for (const auto& p : pts) {
        if (p.label == label) out.push_back(p.p);
    }
    return out;
}

static std::vector<Vec3> selectTrunk(const std::vector<LocalPoint>& pts) {
    std::vector<Vec3> out;
    for (const auto& p : pts) {
        if (p.label == 0) out.push_back(p.p);
    }
    return out;
}

static std::vector<Vec3> buildTrunkSkeleton(const std::vector<LocalPoint>& pts, const Frame& f, const Stats& st, int samples) {
    std::vector<Vec3> skel;
    skel.reserve(static_cast<std::size_t>(samples));
    const double sMin = st.s01;
    const double sMax = st.s99;
    const double bin = (sMax - sMin) / static_cast<double>(samples);

    for (int i = 0; i < samples; ++i) {
        const double a = sMin + bin * i;
        const double b = (i + 1 == samples) ? sMax : a + bin;
        std::vector<double> ss, tt, zz;
        for (const auto& p : pts) {
            if (p.label != 0) continue;
            if (p.s < a || p.s > b) continue;
            ss.push_back(p.s);
            tt.push_back(p.t);
            zz.push_back(p.h);
        }
        if (ss.size() < 30) continue;
        skel.push_back(fromLocal(f, median(ss), median(tt), median(zz)));
    }

    if (skel.size() >= 5) {
        auto smoothed = skel;
        for (std::size_t i = 1; i + 1 < skel.size(); ++i) {
            smoothed[i] = (skel[i - 1] + skel[i] * 2.0 + skel[i + 1]) / 4.0;
        }
        skel = std::move(smoothed);
    }
    return skel;
}

static std::vector<Vec3> buildLegSkeleton(const std::vector<LocalPoint>& pts, const Frame& f, int label, int samples) {
    std::vector<LocalPoint> leg;
    for (const auto& p : pts) {
        if (p.label == label) leg.push_back(p);
    }
    if (leg.size() < 50) return {};

    std::vector<double> z;
    z.reserve(leg.size());
    for (const auto& p : leg) z.push_back(p.h);
    const double zMin = percentile(z, 0.02);
    const double zMax = percentile(z, 0.98);
    const double bin = (zMax - zMin) / static_cast<double>(samples);

    std::vector<Vec3> out;
    for (int i = 0; i < samples; ++i) {
        const double a = zMin + bin * i;
        const double b = (i + 1 == samples) ? zMax : a + bin;
        std::vector<double> ss, tt, hh;
        for (const auto& p : leg) {
            if (p.h < a || p.h > b) continue;
            ss.push_back(p.s);
            tt.push_back(p.t);
            hh.push_back(p.h);
        }
        if (ss.size() < 5) continue;
        out.push_back(fromLocal(f, median(ss), median(tt), median(hh)));
    }
    return out;
}

static bool writePcdAscii(const fs::path& path, const std::vector<Vec3>& pts) {
    fs::create_directories(path.parent_path());
    std::ofstream o(path);
    if (!o) return false;
    o << "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n";
    o << "WIDTH " << pts.size() << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n";
    o << "POINTS " << pts.size() << "\nDATA ascii\n";
    o << std::fixed << std::setprecision(8);
    for (const auto& p : pts) o << p.x << ' ' << p.y << ' ' << p.z << '\n';
    return true;
}

static bool writeTxtPoints(const fs::path& path, const std::vector<Vec3>& pts) {
    fs::create_directories(path.parent_path());
    std::ofstream o(path);
    if (!o) return false;
    o << std::fixed << std::setprecision(8);
    for (const auto& p : pts) o << p.x << ' ' << p.y << ' ' << p.z << '\n';
    return true;
}

static bool writeSegPly(const fs::path& path, const std::vector<LocalPoint>& pts) {
    fs::create_directories(path.parent_path());
    std::ofstream o(path);
    if (!o) return false;
    o << "ply\nformat ascii 1.0\nelement vertex " << pts.size() << "\n";
    o << "property float x\nproperty float y\nproperty float z\n";
    o << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    const std::array<std::array<int, 3>, 6> colors{{
        {210, 210, 210}, {230, 70, 70}, {70, 190, 80},
        {70, 130, 230}, {230, 190, 60}, {150, 90, 220}
    }};
    o << std::fixed << std::setprecision(8);
    for (const auto& p : pts) {
        const int label = std::clamp(p.label, 0, 5);
        const auto c = colors[static_cast<std::size_t>(label)];
        o << p.p.x << ' ' << p.p.y << ' ' << p.p.z << ' '
          << c[0] << ' ' << c[1] << ' ' << c[2] << '\n';
    }
    return true;
}

struct Options {
    fs::path input;
    fs::path outDir;
    double voxel = 0.006;
    int trunkSamples = 36;
    int legSamples = 8;
};

static void usage() {
    std::cout
        << "Usage: pig_reconstruction_pipeline.exe <input.pcd> [output_dir] [--voxel 0.006]\n"
        << "Outputs segmented PCD/PLY and trunk/leg skeleton txt files.\n";
}

static bool parseArgs(int argc, char** argv, Options& opt) {
    if (argc < 2) {
        usage();
        return false;
    }
    opt.input = argv[1];
    std::size_t i = 2;
    if (i < static_cast<std::size_t>(argc) && std::string(argv[i]).rfind("--", 0) != 0) {
        opt.outDir = argv[i++];
    }
    while (i < static_cast<std::size_t>(argc)) {
        const std::string a = argv[i++];
        if (a == "--voxel" && i < static_cast<std::size_t>(argc)) {
            opt.voxel = std::atof(argv[i++]);
        } else if (a == "--trunk-samples" && i < static_cast<std::size_t>(argc)) {
            opt.trunkSamples = std::atoi(argv[i++]);
        } else if (a == "--leg-samples" && i < static_cast<std::size_t>(argc)) {
            opt.legSamples = std::atoi(argv[i++]);
        } else if (a == "--help" || a == "-h") {
            usage();
            std::exit(0);
        } else {
            std::cerr << "[Error] Unknown or incomplete argument: " << a << "\n";
            return false;
        }
    }
    if (opt.outDir.empty()) {
        opt.outDir = opt.input.parent_path() / (opt.input.stem().string() + "_pipeline");
    }
    return true;
}

int main(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) return 2;

    std::vector<Vec3> raw;
    if (!loadPcd(opt.input, raw)) return 1;
    std::vector<Vec3> clean;
    clean.reserve(raw.size());
    for (const auto& p : raw) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
            std::abs(p.x) < 50.0 && std::abs(p.y) < 50.0 && std::abs(p.z) < 50.0) {
            clean.push_back(p);
        }
    }

    const auto down = voxelDownsample(clean, opt.voxel);
    const Frame frame = computePigFrame(down);
    auto local = toLocal(down, frame);
    const Stats stats = computeStats(local);
    segmentParts(local, stats);

    fs::create_directories(opt.outDir);
    const auto trunk = selectTrunk(local);
    std::array<std::vector<Vec3>, 4> legs;
    for (int k = 0; k < 4; ++k) legs[static_cast<std::size_t>(k)] = selectLabel(local, k + 1);
    const auto other = selectLabel(local, 5);
    const auto trunkSkel = buildTrunkSkeleton(local, frame, stats, opt.trunkSamples);

    std::vector<Vec3> combinedSkel = trunkSkel;
    std::array<std::vector<Vec3>, 4> legSkels;
    for (int k = 0; k < 4; ++k) {
        legSkels[static_cast<std::size_t>(k)] = buildLegSkeleton(local, frame, k + 1, opt.legSamples);
        combinedSkel.insert(combinedSkel.end(),
                            legSkels[static_cast<std::size_t>(k)].begin(),
                            legSkels[static_cast<std::size_t>(k)].end());
    }

    writePcdAscii(opt.outDir / "01_downsampled_clean.pcd", down);
    writePcdAscii(opt.outDir / "02_trunk.pcd", trunk);
    for (int k = 0; k < 4; ++k) {
        writePcdAscii(opt.outDir / ("03_leg" + std::to_string(k) + ".pcd"), legs[static_cast<std::size_t>(k)]);
    }
    writePcdAscii(opt.outDir / "04_low_unassigned.pcd", other);
    writeSegPly(opt.outDir / "05_segmentation_colored.ply", local);
    writeTxtPoints(opt.outDir / "06_trunk_skeleton.txt", trunkSkel);
    for (int k = 0; k < 4; ++k) {
        writeTxtPoints(opt.outDir / ("07_leg" + std::to_string(k) + "_skeleton.txt"), legSkels[static_cast<std::size_t>(k)]);
    }
    writeTxtPoints(opt.outDir / "08_combined_skeleton.txt", combinedSkel);

    std::ofstream report(opt.outDir / "report.txt");
    report << std::fixed << std::setprecision(6);
    report << "input: " << opt.input.string() << "\n";
    report << "raw_points: " << raw.size() << "\n";
    report << "finite_points: " << clean.size() << "\n";
    report << "voxel_m: " << opt.voxel << "\n";
    report << "downsampled_points: " << down.size() << "\n";
    report << "trunk_points: " << trunk.size() << "\n";
    for (int k = 0; k < 4; ++k) report << "leg" << k << "_points: " << legs[static_cast<std::size_t>(k)].size() << "\n";
    report << "low_unassigned_points: " << other.size() << "\n";
    report << "trunk_skeleton_points: " << trunkSkel.size() << "\n";
    for (int k = 0; k < 4; ++k) report << "leg" << k << "_skeleton_points: " << legSkels[static_cast<std::size_t>(k)].size() << "\n";
    report << "combined_skeleton_points: " << combinedSkel.size() << "\n";
    report << "local_s_1_99: " << stats.s01 << " " << stats.s99 << "\n";
    report << "local_t_2_98: " << stats.t02 << " " << stats.t98 << "\n";
    report << "z_2_98: " << stats.z02 << " " << stats.z98 << "\n";
    report << "low_cut: " << stats.lowCut << "\n";
    report << "trunk_cut: " << stats.trunkCut << "\n";

    std::cout << "=== Pig reconstruction pipeline ===\n";
    std::cout << "input      : " << opt.input << "\n";
    std::cout << "output_dir : " << opt.outDir << "\n";
    std::cout << "raw/down   : " << raw.size() << " -> " << down.size() << "\n";
    std::cout << "trunk      : " << trunk.size() << "\n";
    for (int k = 0; k < 4; ++k) {
        std::cout << "leg" << k << "       : " << legs[static_cast<std::size_t>(k)].size() << "\n";
    }
    std::cout << "unassigned : " << other.size() << "\n";
    std::cout << "skeleton   : trunk=" << trunkSkel.size() << ", combined=" << combinedSkel.size() << "\n";
    return 0;
}
