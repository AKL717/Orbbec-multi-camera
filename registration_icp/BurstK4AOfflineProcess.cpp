/**
 * BurstK4AOfflineProcess
 *
 * Offline post-processing for MultiDeviceSyncK4A burst captures.
 * Input: a pig capture folder containing per-camera burst depth PNG/RGB JPG.
 * Output: per-camera local/registered PCD and merged registered PCD per burst frame.
 *
 * Preferred workflow: the capture program stores K4A calibration files under
 * capture/calibration, so this tool can run without cameras connected.
 * For older captures without saved calibration, it falls back to connected devices.
 */

#include <k4a/k4a.h>
#include <opencv2/opencv.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <cmath>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>

const std::string SN_MASTER  = "CL87B53001A";
const std::string SN_SLAVE_1 = "CL87B53003Z";
const std::string SN_SLAVE_2 = "CL87B53003T";
const std::string DEFAULT_TRANSFORM_FILE = "C:/Users/Guadalajara/Desktop/rotated_new.txt";
const std::string PICKING_FILE = "C:/Users/Guadalajara/Desktop/picking_list.txt";
const std::string DEFAULT_DATA_ROOT = "data";

static float CROP_X_MIN = -1.0f, CROP_X_MAX = 1.0f;
static float CROP_Y_MIN = -1.0f, CROP_Y_MAX = 1.0f;
static float CROP_Z_MIN = -0.05f, CROP_Z_MAX = 1.0f;

const float GROUND_DIST_THRESH      = 0.010f;
const int   GROUND_RANSAC_ITERS     = 800;
const float GROUND_BOTTOM_RATIO     = 0.30f;
const float GROUND_MIN_ABS_NZ       = 0.85f;
const float GROUND_EXTRA_CLIP       = 0.005f;
const int   GROUND_MAX_PASSES       = 1;
const float GROUND_MIN_INLIER_RATIO = 0.25f;
const float GROUND_MAX_BAND         = 0.04f;

const float SPARSE_VOXEL_SIZE    = 0.020f;
const int   SPARSE_MIN_NEIGHBORS = 80;

const float CLUSTER_TOLERANCE = 0.020f;
const int   CLUSTER_MIN_SIZE  = 2000;

const int   SOR_K             = 16;
const float SOR_ALPHA         = 3.5f;
const float SOR_SEARCH_RADIUS = 0.025f;

const int   EDGEFLAP_K      = 40;
const float EDGEFLAP_THRESH = 0.35f;

struct PointXYZ {
    float x, y, z;
};

struct VoxKey {
    int x, y, z;
    bool operator==(const VoxKey &o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VoxKeyHash {
    size_t operator()(const VoxKey &v) const {
        return (size_t)((uint32_t)v.x * 73856093u) ^
               (size_t)((uint32_t)v.y * 19349663u) ^
               (size_t)((uint32_t)v.z * 83492791u);
    }
};

static void ensureDir(const std::string &path) {
    _mkdir(path.c_str());
}

struct SavedK4ACalibrationHeader {
    char magic[16];
    uint32_t version;
    uint32_t structSize;
    int32_t depthMode;
    int32_t colorResolution;
};

static bool loadSavedK4ACalibration(const std::string &captureDir,
                                    const std::string &sn,
                                    k4a_calibration_t &cal) {
    std::string path = captureDir + "/calibration/" + sn + "_k4a_calibration.bin";
    std::ifstream in(path, std::ios::binary);
    if(!in) return false;

    SavedK4ACalibrationHeader header = {};
    in.read(reinterpret_cast<char *>(&header), sizeof(header));
    if(!in || std::strncmp(header.magic, "K4ACALIB_V1", 11) != 0 ||
       header.version != 1 ||
       header.structSize != sizeof(k4a_calibration_t)) {
        std::cerr << "  [Calibration] invalid saved calibration: " << path << std::endl;
        return false;
    }

    in.read(reinterpret_cast<char *>(&cal), sizeof(cal));
    if(!in) {
        std::cerr << "  [Calibration] failed to read saved calibration: " << path << std::endl;
        return false;
    }

    std::cout << "  [Calibration] loaded saved: " << sn
              << " depth_mode=" << header.depthMode
              << " color_resolution=" << header.colorResolution << std::endl;
    return true;
}

static bool loadSavedCalibrations(const std::string &captureDir,
                                  std::map<std::string, k4a_calibration_t> &calibs) {
    calibs.clear();
    k4a_calibration_t cal;
    if(!loadSavedK4ACalibration(captureDir, SN_MASTER, cal)) return false;
    calibs[SN_MASTER] = cal;
    if(!loadSavedK4ACalibration(captureDir, SN_SLAVE_1, cal)) return false;
    calibs[SN_SLAVE_1] = cal;
    if(!loadSavedK4ACalibration(captureDir, SN_SLAVE_2, cal)) return false;
    calibs[SN_SLAVE_2] = cal;
    return true;
}

static std::string joinPath(const std::string &a, const std::string &b) {
    if(a.empty()) return b;
    char last = a[a.size() - 1];
    if(last == '/' || last == '\\') return a + b;
    return a + "/" + b;
}

static std::string baseNameNoExt(const std::string &path) {
    size_t slash = path.find_last_of("/\\");
    size_t start = (slash == std::string::npos) ? 0 : slash + 1;
    size_t dot = path.find_last_of('.');
    if(dot == std::string::npos || dot < start) dot = path.size();
    return path.substr(start, dot - start);
}

static std::string formatIndex(size_t index) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%05zu", index);
    return std::string(buf);
}

static bool fileExists(const std::string &path) {
    DWORD attr = GetFileAttributesA(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static bool dirExists(const std::string &path) {
    DWORD attr = GetFileAttributesA(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
}

static void loadCrop(const std::string &path) {
    std::ifstream in(path);
    if(!in) {
        std::cerr << "[Crop] Cannot open " << path << ", using defaults." << std::endl;
        return;
    }

    std::vector<cv::Point3f> pts(5);
    bool hasPoint[5] = {false, false, false, false, false};
    std::string line;
    while(std::getline(in, line)) {
        int idx = -1;
        float x = 0, y = 0, z = 0;
        if(std::sscanf(line.c_str(), "Point #%d,%f,%f,%f", &idx, &x, &y, &z) == 4 &&
           idx >= 0 && idx < 5) {
            pts[idx] = cv::Point3f(x, y, z);
            hasPoint[idx] = true;
        }
    }

    for(int i = 0; i < 5; ++i) {
        if(!hasPoint[i]) {
            std::cerr << "[Crop] Missing Point #" << i << " in " << path
                      << ", using defaults." << std::endl;
            return;
        }
    }

    CROP_X_MIN = std::min(pts[0].x, pts[1].x);
    CROP_X_MAX = std::max(pts[0].x, pts[1].x);
    CROP_Y_MIN = std::min(pts[2].y, pts[3].y);
    CROP_Y_MAX = std::max(pts[2].y, pts[3].y);
    CROP_Z_MAX = pts[4].z;
    CROP_Z_MIN = -0.05f;

    std::cout << "[Crop] X=[" << CROP_X_MIN << "," << CROP_X_MAX
              << "] Y=[" << CROP_Y_MIN << "," << CROP_Y_MAX
              << "] Z=[" << CROP_Z_MIN << "," << CROP_Z_MAX << "]"
              << "  rule=X(0,1),Y(2,3),Zmax(4)" << std::endl;
}

static bool listBurstDepthFrames(const std::string &captureDir,
                                 const std::string &sn,
                                 std::vector<std::string> &frameNames);

static bool hasBurstDepthFrames(const std::string &captureDir) {
    std::vector<std::string> frames;
    return listBurstDepthFrames(captureDir, SN_MASTER, frames) ||
           listBurstDepthFrames(captureDir, SN_SLAVE_1, frames) ||
           listBurstDepthFrames(captureDir, SN_SLAVE_2, frames);
}

static bool findLatestBurstCaptureDir(const std::string &dataRoot, std::string &outDir) {
    outDir.clear();
    std::string pattern = joinPath(dataRoot, "*");
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern.c_str(), &fd);
    if(h == INVALID_HANDLE_VALUE) return false;

    FILETIME bestTime = {};
    bool found = false;
    do {
        if(!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        std::string name = fd.cFileName;
        if(name == "." || name == "..") continue;

        std::string candidate = joinPath(dataRoot, name);
        if(!hasBurstDepthFrames(candidate)) continue;

        bool newer = !found ||
            CompareFileTime(&fd.ftLastWriteTime, &bestTime) > 0;
        if(newer) {
            found = true;
            bestTime = fd.ftLastWriteTime;
            outDir = candidate;
        }
    } while(FindNextFileA(h, &fd));
    FindClose(h);
    return found;
}

static bool listBurstDepthFrames(const std::string &captureDir,
                                 const std::string &sn,
                                 std::vector<std::string> &frameNames) {
    frameNames.clear();
    std::vector<cv::String> files;
    cv::glob(joinPath(joinPath(joinPath(captureDir, sn), "depth"), "burst_*.png"), files, false);
    std::sort(files.begin(), files.end());
    for(const auto &f : files) frameNames.push_back(baseNameNoExt(std::string(f)));
    return !frameNames.empty();
}

static bool savePCD(const std::string &path, const std::vector<PointXYZ> &pts) {
    std::ofstream out(path);
    if(!out) return false;
    out << "# .PCD v0.7 - Point Cloud Data file format\n";
    out << "VERSION 0.7\n";
    out << "FIELDS x y z\n";
    out << "SIZE 4 4 4\n";
    out << "TYPE F F F\n";
    out << "COUNT 1 1 1\n";
    out << "WIDTH " << pts.size() << "\n";
    out << "HEIGHT 1\n";
    out << "VIEWPOINT 0 0 0 1 0 0 0\n";
    out << "POINTS " << pts.size() << "\n";
    out << "DATA ascii\n";
    out << std::fixed << std::setprecision(6);
    for(const auto &p : pts) out << p.x << " " << p.y << " " << p.z << "\n";
    return true;
}

static std::map<std::string, cv::Matx44f> g_transforms;

static bool loadTransforms(const std::string &path) {
    std::ifstream in(path);
    if(!in) {
        std::cerr << "[Transforms] Cannot open " << path << std::endl;
        return false;
    }

    g_transforms.clear();
    std::string curSN, line;
    std::vector<cv::Vec4f> rows;

    auto flush = [&]() {
        if(curSN.empty() || rows.size() != 4) {
            rows.clear();
            return;
        }
        cv::Matx44f M;
        for(int r = 0; r < 4; ++r)
            for(int c = 0; c < 4; ++c)
                M(r, c) = rows[r][c];
        auto it = g_transforms.find(curSN);
        if(it == g_transforms.end()) g_transforms[curSN] = M;
        else g_transforms[curSN] = M * it->second;
        rows.clear();
    };

    while(std::getline(in, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        size_t b = line.find_last_not_of(" \t\r\n");
        if(a == std::string::npos) continue;
        std::string t = line.substr(a, b - a + 1);
        if(!t.empty() && std::isalpha(static_cast<unsigned char>(t[0])) && t.find('[') == std::string::npos) {
            flush();
            curSN = t;
            continue;
        }
        cv::Vec4f row;
        std::istringstream iss(line);
        if(iss >> row[0] >> row[1] >> row[2] >> row[3]) rows.push_back(row);
        if(rows.size() == 4) flush();
    }
    flush();

    std::cout << "[Transforms] loaded " << g_transforms.size() << " cameras" << std::endl;
    for(const auto &kv : g_transforms) {
        std::cout << "  " << kv.first << " t=("
                  << kv.second(0, 3) << "," << kv.second(1, 3) << "," << kv.second(2, 3)
                  << ")" << std::endl;
    }
    return true;
}

static cv::Matx44f getWorldTransform(const std::string &sn) {
    auto it = g_transforms.find(sn);
    return it != g_transforms.end() ? it->second : cv::Matx44f::eye();
}

static std::vector<PointXYZ> xformCloud(const std::vector<PointXYZ> &pts, const cv::Matx44f &T) {
    std::vector<PointXYZ> out;
    out.reserve(pts.size());
    for(const auto &p : pts) {
        cv::Vec4f v(p.x, p.y, p.z, 1.0f);
        cv::Vec4f q = T * v;
        out.push_back({q[0], q[1], q[2]});
    }
    return out;
}

static std::vector<PointXYZ> cropAABB(const std::vector<PointXYZ> &pts) {
    std::vector<PointXYZ> out;
    out.reserve(pts.size() / 2);
    for(const auto &p : pts) {
        if(p.x >= CROP_X_MIN && p.x <= CROP_X_MAX &&
           p.y >= CROP_Y_MIN && p.y <= CROP_Y_MAX &&
           p.z >= CROP_Z_MIN && p.z <= CROP_Z_MAX) {
            out.push_back(p);
        }
    }
    return out;
}

static int fitHorizontalPlaneRANSAC(const std::vector<PointXYZ> &slice,
                                    float distThresh, int maxIters, float minAbsNz,
                                    uint32_t seed, float outN[4], int &accepted) {
    accepted = 0;
    outN[0] = 0; outN[1] = 0; outN[2] = 1; outN[3] = 0;
    if(slice.size() < 50) return 0;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> pick(0, slice.size() - 1);
    int bestCount = 0;
    for(int it = 0; it < maxIters; ++it) {
        size_t i = pick(rng), j = pick(rng), k = pick(rng);
        if(i == j || j == k || i == k) continue;
        const PointXYZ &p1 = slice[i], &p2 = slice[j], &p3 = slice[k];
        float ux = p2.x - p1.x, uy = p2.y - p1.y, uz = p2.z - p1.z;
        float vx = p3.x - p1.x, vy = p3.y - p1.y, vz = p3.z - p1.z;
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if(nl < 1e-6f) continue;
        nx /= nl; ny /= nl; nz /= nl;
        if(std::fabs(nz) < minAbsNz) continue;
        if(nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
        accepted++;

        float d = -(nx * p1.x + ny * p1.y + nz * p1.z);
        int count = 0;
        for(const auto &p : slice) {
            if(std::fabs(nx * p.x + ny * p.y + nz * p.z + d) < distThresh) count++;
        }
        if(count > bestCount) {
            bestCount = count;
            outN[0] = nx; outN[1] = ny; outN[2] = nz; outN[3] = d;
        }
    }
    return bestCount;
}

static std::vector<PointXYZ> removeGround(const std::vector<PointXYZ> &pts) {
    if(pts.empty()) return pts;

    std::vector<float> zs;
    zs.reserve(pts.size());
    for(const auto &p : pts) zs.push_back(p.z);
    std::sort(zs.begin(), zs.end());
    float medianZ = zs[zs.size() / 2];
    float rawAbsZmin = zs.front();
    size_t idx1pct = (size_t)std::max<ptrdiff_t>(0, (ptrdiff_t)(zs.size() * 0.01));
    float absZmin = zs[idx1pct];
    float zHigh = absZmin + GROUND_MAX_BAND;

    std::cout << "    [Ground] medianZ=" << std::fixed << std::setprecision(3) << medianZ
              << " rawMinZ=" << rawAbsZmin
              << " absZmin(p1%)=" << absZmin
              << " zHigh=" << zHigh
              << " pts=" << pts.size() << std::endl;

    std::vector<PointXYZ> current = pts;
    for(int pass = 1; pass <= GROUND_MAX_PASSES; ++pass) {
        if(current.size() < 200) break;

        float zmin = 1e30f, zmax = -1e30f;
        for(const auto &p : current) {
            zmin = std::min(zmin, p.z);
            zmax = std::max(zmax, p.z);
        }

        float zCutByRatio = zmin + (zmax - zmin) * GROUND_BOTTOM_RATIO;
        float zCut = std::min(zCutByRatio, zHigh);
        if(zCut <= zmin) break;

        std::vector<PointXYZ> slice;
        slice.reserve(current.size() / 3);
        for(const auto &p : current) {
            if(p.z <= zCut) slice.push_back(p);
        }
        if(slice.size() < 100) break;

        float N[4];
        int accepted = 0;
        int inlierN = fitHorizontalPlaneRANSAC(slice, GROUND_DIST_THRESH, GROUND_RANSAC_ITERS,
                                               GROUND_MIN_ABS_NZ, 42u + (uint32_t)pass,
                                               N, accepted);
        float ratio = (float)inlierN / (float)slice.size();

        float mx = 0, my = 0;
        for(const auto &p : slice) { mx += p.x; my += p.y; }
        mx /= (float)slice.size(); my /= (float)slice.size();
        float planeZ = std::fabs(N[2]) > 1e-6f ? -(N[0] * mx + N[1] * my + N[3]) / N[2] : 0.0f;

        std::cout << "    [Ground pass " << pass << "] remain=" << current.size()
                  << " slice=" << slice.size()
                  << " zmin=" << zmin
                  << " zCut=" << zCut
                  << " planeZ=" << planeZ
                  << " inliers=" << inlierN
                  << "(" << std::setprecision(1) << ratio * 100.f << "%)" << std::endl;

        if(accepted == 0 || ratio < GROUND_MIN_INLIER_RATIO) break;
        if(planeZ > zHigh) break;

        std::vector<PointXYZ> kept;
        kept.reserve(current.size());
        int removed = 0;
        for(const auto &p : current) {
            float sdist = N[0] * p.x + N[1] * p.y + N[2] * p.z + N[3];
            if(sdist < GROUND_DIST_THRESH + GROUND_EXTRA_CLIP) {
                removed++;
                continue;
            }
            kept.push_back(p);
        }
        current.swap(kept);
        std::cout << "    -> removed=" << removed << " remain=" << current.size() << std::endl;
    }
    return current;
}

static std::vector<PointXYZ> sparseFilter(const std::vector<PointXYZ> &pts) {
    if(pts.empty()) return pts;
    std::unordered_map<VoxKey, int, VoxKeyHash> density;
    density.reserve(pts.size());
    float inv = 1.0f / SPARSE_VOXEL_SIZE;
    for(const auto &p : pts) {
        density[{(int)std::floor(p.x * inv), (int)std::floor(p.y * inv), (int)std::floor(p.z * inv)}]++;
    }

    std::vector<PointXYZ> out;
    out.reserve(pts.size());
    int removed = 0;
    for(const auto &p : pts) {
        VoxKey k{(int)std::floor(p.x * inv), (int)std::floor(p.y * inv), (int)std::floor(p.z * inv)};
        int sum = 0;
        for(int dx = -1; dx <= 1 && sum < SPARSE_MIN_NEIGHBORS; ++dx)
            for(int dy = -1; dy <= 1 && sum < SPARSE_MIN_NEIGHBORS; ++dy)
                for(int dz = -1; dz <= 1 && sum < SPARSE_MIN_NEIGHBORS; ++dz) {
                    auto it = density.find({k.x + dx, k.y + dy, k.z + dz});
                    if(it != density.end()) sum += it->second;
                }
        if(sum >= SPARSE_MIN_NEIGHBORS) out.push_back(p);
        else removed++;
    }

    std::cout << "    [Sparse] removed=" << removed << " remain=" << out.size() << std::endl;
    return out;
}

static std::vector<PointXYZ> edgeFlap(const std::vector<PointXYZ> &pts) {
    if((int)pts.size() < EDGEFLAP_K) return pts;

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    cloud->resize(pts.size());
    for(size_t i = 0; i < pts.size(); ++i) {
        cloud->points[i].x = pts[i].x;
        cloud->points[i].y = pts[i].y;
        cloud->points[i].z = pts[i].z;
    }

    pcl::search::KdTree<pcl::PointXYZ> tree;
    tree.setInputCloud(cloud);
    std::vector<int> indices(EDGEFLAP_K);
    std::vector<float> distances(EDGEFLAP_K);
    std::vector<float> asymmetry(pts.size(), -1.0f);
    float maxAsym = 0.0f;

    for(size_t i = 0; i < pts.size(); ++i) {
        int found = tree.nearestKSearch((int)i, EDGEFLAP_K, indices, distances);
        if(found < EDGEFLAP_K / 2) continue;

        double cx = 0, cy = 0, cz = 0;
        for(int j = 0; j < found; ++j) {
            cx += cloud->points[indices[j]].x - pts[i].x;
            cy += cloud->points[indices[j]].y - pts[i].y;
            cz += cloud->points[indices[j]].z - pts[i].z;
        }
        cx /= found; cy /= found; cz /= found;

        double cDist = std::sqrt(cx * cx + cy * cy + cz * cz);
        double avgD = 0.0;
        for(int j = 0; j < found; ++j) avgD += std::sqrt(distances[j]);
        avgD /= found;
        if(avgD < 1e-9) continue;

        asymmetry[i] = (float)(cDist / avgD);
        maxAsym = std::max(maxAsym, asymmetry[i]);
    }

    std::vector<PointXYZ> out;
    out.reserve(pts.size());
    int removed = 0;
    for(size_t i = 0; i < pts.size(); ++i) {
        if(asymmetry[i] < 0 || asymmetry[i] <= EDGEFLAP_THRESH) out.push_back(pts[i]);
        else removed++;
    }
    std::cout << "    [EdgeFlap] k=" << EDGEFLAP_K
              << " thresh=" << EDGEFLAP_THRESH
              << " maxAsym=" << maxAsym
              << " removed=" << removed
              << " kept=" << out.size() << std::endl;
    return out;
}

static std::vector<PointXYZ> extractLargestCluster(const std::vector<PointXYZ> &pts) {
    if(pts.empty()) return pts;

    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> grid;
    grid.reserve(pts.size() * 2);
    float inv = 1.0f / CLUSTER_TOLERANCE;
    for(int i = 0; i < (int)pts.size(); ++i) {
        grid[{(int)std::floor(pts[i].x * inv), (int)std::floor(pts[i].y * inv), (int)std::floor(pts[i].z * inv)}].push_back(i);
    }

    std::vector<int> cid(pts.size(), -1);
    std::vector<int> csz;
    for(const auto &kv : grid) {
        if(kv.second.empty() || cid[kv.second[0]] != -1) continue;

        int id = (int)csz.size();
        int sz = 0;
        std::queue<VoxKey> q;
        q.push(kv.first);
        for(int idx : kv.second) cid[idx] = id;
        sz += (int)kv.second.size();

        while(!q.empty()) {
            VoxKey c = q.front();
            q.pop();
            for(int dx = -1; dx <= 1; ++dx)
                for(int dy = -1; dy <= 1; ++dy)
                    for(int dz = -1; dz <= 1; ++dz) {
                        if(dx == 0 && dy == 0 && dz == 0) continue;
                        auto it = grid.find({c.x + dx, c.y + dy, c.z + dz});
                        if(it == grid.end() || it->second.empty()) continue;
                        if(cid[it->second[0]] == id) continue;
                        for(int idx : it->second) cid[idx] = id;
                        sz += (int)it->second.size();
                        q.push(it->first);
                    }
        }
        csz.push_back(sz);
    }

    int bestId = -1, bestSize = 0;
    for(int i = 0; i < (int)csz.size(); ++i) {
        if(csz[i] > bestSize) {
            bestSize = csz[i];
            bestId = i;
        }
    }

    std::vector<int> sorted = csz;
    std::sort(sorted.begin(), sorted.end(), std::greater<int>());
    std::cout << "    [Cluster] " << csz.size() << " clusters, largest=" << bestSize << " Top5:";
    for(int i = 0; i < std::min((int)sorted.size(), 5); ++i) std::cout << " " << sorted[i];
    std::cout << std::endl;

    if(bestId < 0) return {};
    if(bestSize < CLUSTER_MIN_SIZE) {
        std::cout << "    [Cluster] WARNING: largest " << bestSize
                  << " < min " << CLUSTER_MIN_SIZE << std::endl;
    }

    std::vector<PointXYZ> out;
    out.reserve(bestSize);
    for(int i = 0; i < (int)pts.size(); ++i) {
        if(cid[i] == bestId) out.push_back(pts[i]);
    }
    return out;
}

static std::vector<PointXYZ> sorFilter(const std::vector<PointXYZ> &pts) {
    if(pts.size() < (size_t)(SOR_K + 1)) return pts;

    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> grid;
    grid.reserve(pts.size() * 2);
    float inv = 1.0f / SOR_SEARCH_RADIUS;
    for(int i = 0; i < (int)pts.size(); ++i) {
        grid[{(int)std::floor(pts[i].x * inv), (int)std::floor(pts[i].y * inv), (int)std::floor(pts[i].z * inv)}].push_back(i);
    }

    std::vector<float> meanDist(pts.size(), 1e30f);
    std::vector<float> dists;
    dists.reserve(128);
    for(int i = 0; i < (int)pts.size(); ++i) {
        VoxKey sv{(int)std::floor(pts[i].x * inv), (int)std::floor(pts[i].y * inv), (int)std::floor(pts[i].z * inv)};
        dists.clear();
        for(int dx = -1; dx <= 1; ++dx)
            for(int dy = -1; dy <= 1; ++dy)
                for(int dz = -1; dz <= 1; ++dz) {
                    auto it = grid.find({sv.x + dx, sv.y + dy, sv.z + dz});
                    if(it == grid.end()) continue;
                    for(int j : it->second) {
                        if(j == i) continue;
                        float ddx = pts[j].x - pts[i].x;
                        float ddy = pts[j].y - pts[i].y;
                        float ddz = pts[j].z - pts[i].z;
                        dists.push_back(std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz));
                    }
                }
        if((int)dists.size() < SOR_K) continue;
        std::nth_element(dists.begin(), dists.begin() + SOR_K, dists.end());
        float sum = 0.0f;
        for(int m = 0; m < SOR_K; ++m) sum += dists[m];
        meanDist[i] = sum / SOR_K;
    }

    double mu = 0.0, sig = 0.0;
    int cnt = 0;
    for(float d : meanDist) {
        if(d < 1e29f) {
            mu += d;
            cnt++;
        }
    }
    if(cnt == 0) return pts;
    mu /= cnt;
    for(float d : meanDist) {
        if(d < 1e29f) sig += (d - mu) * (d - mu);
    }
    sig = std::sqrt(sig / cnt);
    double th = mu + SOR_ALPHA * sig;

    std::vector<PointXYZ> out;
    out.reserve(pts.size());
    int removed = 0;
    for(int i = 0; i < (int)pts.size(); ++i) {
        if(meanDist[i] <= th) out.push_back(pts[i]);
        else removed++;
    }

    std::cout << "    [SOR] mu=" << mu
              << " sig=" << sig
              << " th=" << th
              << " removed=" << removed
              << " kept=" << out.size() << std::endl;
    return out;
}

static bool loadCalibrationFromConnectedDevices(std::map<std::string, k4a_calibration_t> &calibs,
                                                std::vector<k4a_device_t> &openedDevices) {
    calibs.clear();
    openedDevices.clear();

    uint32_t count = k4a_device_get_installed_count();
    std::cout << "[K4A] installed devices=" << count << std::endl;
    for(uint32_t i = 0; i < count; ++i) {
        k4a_device_t dev = nullptr;
        if(k4a_device_open(i, &dev) != K4A_RESULT_SUCCEEDED || !dev) {
            std::cerr << "  [K4A] failed to open device index " << i << std::endl;
            continue;
        }

        size_t sz = 0;
        k4a_device_get_serialnum(dev, nullptr, &sz);
        std::vector<char> buf(sz);
        if(k4a_device_get_serialnum(dev, buf.data(), &sz) != K4A_BUFFER_RESULT_SUCCEEDED) {
            std::cerr << "  [K4A] failed to get serial for device index " << i << std::endl;
            k4a_device_close(dev);
            continue;
        }
        std::string sn = buf.data();

        k4a_calibration_t cal;
        if(k4a_device_get_calibration(dev,
                                      K4A_DEPTH_MODE_NFOV_UNBINNED,
                                      K4A_COLOR_RESOLUTION_1080P,
                                      &cal) != K4A_RESULT_SUCCEEDED) {
            std::cerr << "  [K4A] failed to get calibration: " << sn << std::endl;
            k4a_device_close(dev);
            continue;
        }

        calibs[sn] = cal;
        openedDevices.push_back(dev);
        std::cout << "  [K4A] calibration OK: " << sn << std::endl;
    }

    return calibs.count(SN_MASTER) && calibs.count(SN_SLAVE_1) && calibs.count(SN_SLAVE_2);
}

static std::vector<PointXYZ> depthPngToPointCloud(const std::string &depthPath,
                                                  k4a_transformation_t transform) {
    std::vector<PointXYZ> pts;

    cv::Mat depth = cv::imread(depthPath, cv::IMREAD_UNCHANGED);
    if(depth.empty()) {
        std::cerr << "  [Depth] cannot read " << depthPath << std::endl;
        return pts;
    }
    if(depth.type() != CV_16UC1) {
        std::cerr << "  [Depth] expected CV_16UC1, got type=" << depth.type()
                  << " path=" << depthPath << std::endl;
        return pts;
    }
    if(!depth.isContinuous()) depth = depth.clone();

    int w = depth.cols;
    int h = depth.rows;
    k4a_image_t dimg = nullptr;
    if(k4a_image_create(K4A_IMAGE_FORMAT_DEPTH16,
                        w,
                        h,
                        w * static_cast<int>(sizeof(uint16_t)),
                        &dimg) != K4A_RESULT_SUCCEEDED) {
        std::cerr << "  [K4A] failed to create depth image" << std::endl;
        return pts;
    }
    std::memcpy(k4a_image_get_buffer(dimg), depth.ptr<uint16_t>(), depth.total() * sizeof(uint16_t));

    k4a_image_t xyz = nullptr;
    if(k4a_image_create(K4A_IMAGE_FORMAT_CUSTOM,
                        w,
                        h,
                        w * 3 * static_cast<int>(sizeof(int16_t)),
                        &xyz) != K4A_RESULT_SUCCEEDED) {
        k4a_image_release(dimg);
        std::cerr << "  [K4A] failed to create xyz image" << std::endl;
        return pts;
    }

    if(k4a_transformation_depth_image_to_point_cloud(transform,
                                                     dimg,
                                                     K4A_CALIBRATION_TYPE_DEPTH,
                                                     xyz) != K4A_RESULT_SUCCEEDED) {
        k4a_image_release(xyz);
        k4a_image_release(dimg);
        std::cerr << "  [K4A] depth to point cloud failed: " << depthPath << std::endl;
        return pts;
    }

    int16_t *data = reinterpret_cast<int16_t *>(k4a_image_get_buffer(xyz));
    pts.reserve(static_cast<size_t>(w) * h);
    for(int y = 0; y < h; ++y) {
        for(int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            int16_t px = data[idx + 0];
            int16_t py = data[idx + 1];
            int16_t pz = data[idx + 2];
            if(pz == 0) continue;
            pts.push_back({px / 1000.0f, py / 1000.0f, pz / 1000.0f});
        }
    }

    k4a_image_release(xyz);
    k4a_image_release(dimg);
    return pts;
}

int main(int argc, char **argv) {
    std::string captureDir;
    std::string transformFile = DEFAULT_TRANSFORM_FILE;

    if(argc >= 2) {
        captureDir = argv[1];
        if(argc >= 3) transformFile = argv[2];
    }
    else {
        if(!findLatestBurstCaptureDir(DEFAULT_DATA_ROOT, captureDir)) {
            std::cout << "Usage:\n"
                      << "  BurstK4AOfflineProcess.exe <capture_dir> [transform_file]\n\n"
                      << "No arguments were provided, and no burst capture folder was found under ./data.\n";
            std::cout << "Press Enter to exit...";
            std::cin.get();
            return 0;
        }
        std::cout << "[Auto] No capture_dir argument. Using latest burst folder: "
                  << captureDir << std::endl;
    }

    if(!dirExists(captureDir)) {
        std::cerr << "[Error] capture_dir does not exist: " << captureDir << std::endl;
        std::cout << "Press Enter to exit...";
        std::cin.get();
        return -1;
    }

    if(!loadTransforms(transformFile)) {
        std::cout << "Press Enter to exit...";
        std::cin.get();
        return -1;
    }
    loadCrop(PICKING_FILE);

    std::map<std::string, k4a_calibration_t> calibs;
    std::vector<k4a_device_t> openedDevices;
    if(loadSavedCalibrations(captureDir, calibs)) {
        std::cout << "[Calibration] using saved calibration files from capture folder." << std::endl;
    }
    else {
        std::cout << "[Calibration] saved calibration not found or incomplete; trying connected devices..." << std::endl;
        if(!loadCalibrationFromConnectedDevices(calibs, openedDevices)) {
            std::cerr << "[Error] No saved calibration and the same three K4A devices are not connected." << std::endl;
            std::cerr << "        New captures should contain capture/calibration/*.bin. For old captures, connect cameras once." << std::endl;
            for(auto dev : openedDevices) k4a_device_close(dev);
            std::cout << "Press Enter to exit...";
            std::cin.get();
            return -1;
        }
    }

    std::map<std::string, k4a_transformation_t> transforms;
    transforms[SN_MASTER] = k4a_transformation_create(&calibs[SN_MASTER]);
    transforms[SN_SLAVE_1] = k4a_transformation_create(&calibs[SN_SLAVE_1]);
    transforms[SN_SLAVE_2] = k4a_transformation_create(&calibs[SN_SLAVE_2]);

    std::vector<std::string> sns = {SN_SLAVE_2, SN_SLAVE_1, SN_MASTER};
    std::vector<std::string> frames;
    bool found = false;
    for(const auto &sn : sns) {
        if(listBurstDepthFrames(captureDir, sn, frames)) {
            found = true;
            break;
        }
    }
    if(!found) {
        std::cerr << "[Error] No burst_*.png depth frames found in " << captureDir << std::endl;
        for(auto &kv : transforms) k4a_transformation_destroy(kv.second);
        for(auto dev : openedDevices) k4a_device_close(dev);
        return -1;
    }

    ensureDir(joinPath(captureDir, "merged"));
    for(const auto &sn : sns) {
        ensureDir(joinPath(joinPath(captureDir, sn), "pointcloud_burst_offline"));
        ensureDir(joinPath(joinPath(captureDir, sn), "pointcloud_registered_burst_offline"));
    }

    size_t processed = 0;
    std::ofstream summary(joinPath(joinPath(captureDir, "merged"), "burst_offline_process_summary.csv"));
    summary << "frame";
    for(const auto &sn : sns) {
        summary << "," << sn << "_local," << sn << "_registered,"
                << sn << "_crop," << sn << "_clean";
    }
    summary << ",raw_merged,preprocessed_merged,pig_cluster,pig_sor\n";

    for(size_t fi = 0; fi < frames.size(); ++fi) {
        const std::string &frameName = frames[fi];
        std::vector<PointXYZ> rawMerged;
        std::vector<PointXYZ> processedMerged;
        std::vector<size_t> localCounts, regCounts, cropCounts, cleanCounts;
        bool ok = true;

        for(const auto &sn : sns) {
            std::string depthPath = joinPath(joinPath(joinPath(captureDir, sn), "depth"), frameName + ".png");
            if(!fileExists(depthPath)) {
                std::cerr << "  [Skip] missing " << depthPath << std::endl;
                ok = false;
                break;
            }

            auto local = depthPngToPointCloud(depthPath, transforms[sn]);
            auto reg = xformCloud(local, getWorldTransform(sn));
            auto crop = cropAABB(reg);
            std::cout << "  [" << frameName << "] " << sn
                      << " local=" << local.size()
                      << " reg=" << reg.size()
                      << " crop=" << crop.size() << std::endl;
            auto noGnd = removeGround(crop);
            auto dense = sparseFilter(noGnd);
            auto clean = edgeFlap(dense);

            localCounts.push_back(local.size());
            regCounts.push_back(reg.size());
            cropCounts.push_back(crop.size());
            cleanCounts.push_back(clean.size());

            savePCD(joinPath(joinPath(joinPath(captureDir, sn), "pointcloud_burst_offline"), frameName + ".pcd"), local);
            savePCD(joinPath(joinPath(joinPath(captureDir, sn), "pointcloud_registered_burst_offline"), frameName + ".pcd"), reg);
            savePCD(joinPath(joinPath(joinPath(captureDir, sn), "pointcloud_registered_burst_offline"), frameName + "_nogrd.pcd"), clean);

            rawMerged.insert(rawMerged.end(), reg.begin(), reg.end());
            processedMerged.insert(processedMerged.end(), clean.begin(), clean.end());
        }

        if(!ok) continue;

        std::string mergedDir = joinPath(captureDir, "merged");
        savePCD(joinPath(mergedDir, frameName + "_merged_registered_raw.pcd"), rawMerged);
        savePCD(joinPath(mergedDir, frameName + "_merged.pcd"), processedMerged);

        auto pig = extractLargestCluster(processedMerged);
        savePCD(joinPath(mergedDir, frameName + "_merged_pig.pcd"), pig);

        auto pigSor = sorFilter(pig);
        savePCD(joinPath(mergedDir, frameName + "_merged_pig_sor.pcd"), pigSor);

        summary << frameName;
        for(size_t i = 0; i < sns.size(); ++i) {
            summary << "," << localCounts[i] << "," << regCounts[i]
                    << "," << cropCounts[i] << "," << cleanCounts[i];
        }
        summary << "," << rawMerged.size()
                << "," << processedMerged.size()
                << "," << pig.size()
                << "," << pigSor.size() << "\n";

        ++processed;
        std::cout << "  [" << formatIndex(processed - 1) << "] " << frameName
                  << " raw=" << rawMerged.size()
                  << " clean=" << processedMerged.size()
                  << " pig=" << pig.size()
                  << " sor=" << pigSor.size() << std::endl;
    }

    summary.close();

    for(auto &kv : transforms) k4a_transformation_destroy(kv.second);
    for(auto dev : openedDevices) k4a_device_close(dev);

    std::cout << "[Done] processed frames=" << processed
              << " summary=" << joinPath(joinPath(captureDir, "merged"), "burst_offline_process_summary.csv")
              << std::endl;
    return 0;
}
