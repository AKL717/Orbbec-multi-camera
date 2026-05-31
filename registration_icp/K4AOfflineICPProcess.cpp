/*
 * K4AOfflineICPProcess
 *
 * Offline ICP pass for a captured K4A pig folder. It reuses the same
 * point-to-plane joint ICP parameters as MultiDeviceSyncICP640.
 *
 * Input:
 *   <capture_dir>/<SN>/pointcloud_registered/00000.pcd
 *
 * Output:
 *   per-camera *_icp.pcd
 *   merged/00000_merged_icp.pcd
 *   merged/00000_merged_icp_pig.pcd
 *   merged/00000_merged_icp_pig_sor.pcd
 */

#include <opencv2/opencv.hpp>

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

const std::string SN_MASTER  = "CL87B53001A";
const std::string SN_SLAVE_1 = "CL87B53003Z";
const std::string SN_SLAVE_2 = "CL87B53003T";
const std::string PICKING_FILE = "picking_list.txt";
const std::string PICKING_FILE_FALLBACK = "C:/Users/Guadalajara/Desktop/picking_list.txt";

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

const int   EDGEFLAP_K      = 40;
const float EDGEFLAP_THRESH = 0.35f;

const int   ICP_MAX_ITERS           = 25;
const float ICP_TRANS_TOL           = 0.0001f;
const float ICP_ROT_TOL             = 0.0003f;
const int   ICP_JOINT_ROUNDS        = 1;
const float ICP_JOINT_CORR_SCHEDULE[ICP_JOINT_ROUNDS] = { 0.008f };
const float ICP_JOINT_CONV_T        = 0.0005f;
const float ICP_JOINT_CONV_R        = 0.001f;
const float ICP_MAX_APPLY_TRANSLATION = 0.012f; // meters, keep ICP as a bounded correction on rotated extrinsics
const float ICP_MAX_APPLY_ROTATION    = 0.01745f; // radians, about 1 degree

const float CLUSTER_TOLERANCE = 0.020f;
const int   CLUSTER_MIN_SIZE  = 2000;

const int   SOR_K             = 16;
const float SOR_ALPHA         = 3.5f;
const float SOR_SEARCH_RADIUS = 0.025f;

struct PointXYZ {
    float x, y, z;
};

struct VoxKey {
    int x, y, z;
    bool operator==(const VoxKey &o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VoxKeyHash {
    size_t operator()(const VoxKey &v) const {
        return (size_t)((uint32_t)v.x * 73856093u) ^
               (size_t)((uint32_t)v.y * 19349663u) ^
               (size_t)((uint32_t)v.z * 83492791u);
    }
};

static std::string joinPath(const std::string &a, const std::string &b) {
    if(a.empty()) return b;
    char last = a[a.size() - 1];
    if(last == '/' || last == '\\') return a + b;
    return a + "/" + b;
}

static void ensureDir(const std::string &path) {
    _mkdir(path.c_str());
}

static std::string exeDir() {
    char path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
    std::string s(path, n);
    size_t slash = s.find_last_of("/\\");
    return slash == std::string::npos ? "." : s.substr(0, slash);
}

static bool fileExists(const std::string &path) {
    struct _stat st;
    return _stat(path.c_str(), &st) == 0 && !(st.st_mode & _S_IFDIR);
}

static std::string resolvePickingFile(const std::string &captureDir, const std::string &frame) {
    std::vector<std::string> candidates = {
        joinPath(joinPath(captureDir, "merged"), frame + "_picking_list.txt"),
        joinPath(captureDir, PICKING_FILE),
        exeDir() + "\\" + PICKING_FILE,
        PICKING_FILE,
        PICKING_FILE_FALLBACK
    };

    for(const auto &candidate : candidates) {
        if(fileExists(candidate)) {
            std::cout << "[Config] picking=" << candidate << std::endl;
            return candidate;
        }
    }

    std::cerr << "[Config] WARNING: picking file not found. Tried:" << std::endl;
    for(const auto &candidate : candidates) std::cerr << "  - " << candidate << std::endl;
    return candidates.front();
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

    struct AxisPick {
        int a = -1;
        int b = -1;
        float span = -1.0f;
    };

    auto pickLargestSpan = [&](int axis, const bool blocked[5]) {
        AxisPick best;
        for(int a = 0; a < 5; ++a) {
            if(blocked[a]) continue;
            for(int b = a + 1; b < 5; ++b) {
                if(blocked[b]) continue;
                float va = axis == 0 ? pts[a].x : (axis == 1 ? pts[a].y : pts[a].z);
                float vb = axis == 0 ? pts[b].x : (axis == 1 ? pts[b].y : pts[b].z);
                float span = std::fabs(va - vb);
                if(span > best.span) best = {a, b, span};
            }
        }
        return best;
    };

    bool blocked[5] = {false, false, false, false, false};
    AxisPick zPick = pickLargestSpan(2, blocked);
    if(zPick.a < 0 || zPick.b < 0) {
        std::cerr << "[Crop] Failed to infer Z threshold from " << path
                  << ", using defaults." << std::endl;
        return;
    }

    const int zMaxIdx = pts[zPick.a].z >= pts[zPick.b].z ? zPick.a : zPick.b;
    blocked[zMaxIdx] = true;

    AxisPick xPick = pickLargestSpan(0, blocked);
    AxisPick yPick = pickLargestSpan(1, blocked);
    if(xPick.a < 0 || xPick.b < 0 || yPick.a < 0 || yPick.b < 0) {
        std::cerr << "[Crop] Failed to infer X/Y ranges after excluding Z point from "
                  << path << ", using defaults." << std::endl;
        return;
    }

    CROP_X_MIN = std::min(pts[xPick.a].x, pts[xPick.b].x);
    CROP_X_MAX = std::max(pts[xPick.a].x, pts[xPick.b].x);
    CROP_Y_MIN = std::min(pts[yPick.a].y, pts[yPick.b].y);
    CROP_Y_MAX = std::max(pts[yPick.a].y, pts[yPick.b].y);
    CROP_Z_MAX = pts[zMaxIdx].z;
    CROP_Z_MIN = -0.05f;
    std::cout << "[Crop] X=[" << CROP_X_MIN << "," << CROP_X_MAX
              << "] Y=[" << CROP_Y_MIN << "," << CROP_Y_MAX
              << "] Z=[" << CROP_Z_MIN << "," << CROP_Z_MAX << "]"
              << " rule=auto-largest-span"
              << " X(" << xPick.a << "," << xPick.b << ")"
              << " Y(" << yPick.a << "," << yPick.b << ")"
              << " Z(" << zPick.a << "," << zPick.b << ")->max#" << zMaxIdx
              << std::endl;
}

static bool loadPCD(const std::string &path, std::vector<PointXYZ> &pts) {
    pcl::PointCloud<pcl::PointXYZ> cloud;
    if(pcl::io::loadPCDFile<pcl::PointXYZ>(path, cloud) != 0) {
        std::cerr << "[Error] failed to read PCD: " << path << std::endl;
        return false;
    }
    pts.clear();
    pts.reserve(cloud.size());
    for(const auto &p : cloud.points) {
        if(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
            pts.push_back({p.x, p.y, p.z});
        }
    }
    return true;
}

static bool savePCD(const std::string &path, const std::vector<PointXYZ> &pts) {
    pcl::PointCloud<pcl::PointXYZ> cloud;
    cloud.resize(pts.size());
    cloud.width = (uint32_t)pts.size();
    cloud.height = 1;
    cloud.is_dense = false;
    for(size_t i = 0; i < pts.size(); ++i) {
        cloud.points[i].x = pts[i].x;
        cloud.points[i].y = pts[i].y;
        cloud.points[i].z = pts[i].z;
    }
    return pcl::io::savePCDFileBinary(path, cloud) == 0;
}

static std::vector<PointXYZ> transformPointCloud(const std::vector<PointXYZ> &pts,
                                                 const cv::Matx44f &T) {
    std::vector<PointXYZ> out;
    out.reserve(pts.size());
    for(const auto &p : pts) {
        float x = T(0, 0) * p.x + T(0, 1) * p.y + T(0, 2) * p.z + T(0, 3);
        float y = T(1, 0) * p.x + T(1, 1) * p.y + T(1, 2) * p.z + T(1, 3);
        float z = T(2, 0) * p.x + T(2, 1) * p.y + T(2, 2) * p.z + T(2, 3);
        out.push_back({x, y, z});
    }
    return out;
}

static cv::Matx44f clampDeltaTransform(const cv::Matx44f &delta,
                                        float maxTranslation,
                                        float maxRotation) {
    cv::Vec3f t(delta(0, 3), delta(1, 3), delta(2, 3));
    float tLen = std::sqrt(t.dot(t));

    cv::Matx33f R;
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            R(r, c) = delta(r, c);

    cv::Mat Rmat(3, 3, CV_32F);
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            Rmat.at<float>(r, c) = R(r, c);
    cv::Mat rvec;
    cv::Rodrigues(Rmat, rvec);
    cv::Vec3f rv(rvec.at<float>(0), rvec.at<float>(1), rvec.at<float>(2));
    float rLen = std::sqrt(rv.dot(rv));

    float tScale = (tLen > maxTranslation && tLen > 1e-9f) ? (maxTranslation / tLen) : 1.0f;
    float rScale = (rLen > maxRotation && rLen > 1e-9f) ? (maxRotation / rLen) : 1.0f;
    t *= tScale;
    rv *= rScale;

    cv::Mat rvecClamped = (cv::Mat_<float>(3, 1) << rv[0], rv[1], rv[2]);
    cv::Mat RclampedMat;
    cv::Rodrigues(rvecClamped, RclampedMat);

    cv::Matx44f out = cv::Matx44f::eye();
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            out(r, c) = RclampedMat.at<float>(r, c);
    out(0, 3) = t[0];
    out(1, 3) = t[1];
    out(2, 3) = t[2];

    if(tScale < 1.0f || rScale < 1.0f) {
        std::cout << "    [ICP clamp] requested |t|=" << tLen
                  << "m |r|=" << rLen
                  << "rad -> applied |t|=" << std::sqrt(t.dot(t))
                  << "m |r|=" << std::sqrt(rv.dot(rv)) << "rad" << std::endl;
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
    std::cout << "    [EdgeFlap-postICP] k=" << EDGEFLAP_K
              << " thresh=" << EDGEFLAP_THRESH
              << " maxAsym=" << maxAsym
              << " removed=" << removed
              << " kept=" << out.size() << std::endl;
    return out;
}

static cv::Matx44f runICP(const std::vector<PointXYZ> &src,
                          const std::vector<PointXYZ> &tgt,
                          float maxCorrDist, int maxIters,
                          float transTol, float rotTol) {
    cv::Matx44f T_total = cv::Matx44f::eye();
    if(src.size() < 50 || tgt.size() < 50) {
        std::cout << "    [ICP-P2L] src/tgt too small, skip (src="
                  << src.size() << " tgt=" << tgt.size() << ")" << std::endl;
        return T_total;
    }

    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> grid;
    grid.reserve(tgt.size() * 2);
    float inv = 1.0f / maxCorrDist;
    for(int i = 0; i < (int)tgt.size(); ++i) {
        grid[{(int)std::floor(tgt[i].x * inv),
              (int)std::floor(tgt[i].y * inv),
              (int)std::floor(tgt[i].z * inv)}].push_back(i);
    }
    float r2 = maxCorrDist * maxCorrDist;

    std::vector<cv::Vec3f> normals(tgt.size(), cv::Vec3f(0, 0, 0));
    std::vector<float> weights(tgt.size(), 0.0f);
    std::vector<uint8_t> normalOk(tgt.size(), 0);
    for(int i = 0; i < (int)tgt.size(); ++i) {
        VoxKey k{(int)std::floor(tgt[i].x * inv),
                 (int)std::floor(tgt[i].y * inv),
                 (int)std::floor(tgt[i].z * inv)};
        double cx = 0, cy = 0, cz = 0;
        int cnt = 0;
        for(int dx = -1; dx <= 1; ++dx)
            for(int dy = -1; dy <= 1; ++dy)
                for(int dz = -1; dz <= 1; ++dz) {
                    auto it2 = grid.find({k.x + dx, k.y + dy, k.z + dz});
                    if(it2 == grid.end()) continue;
                    for(int j : it2->second) {
                        float ddx = tgt[j].x - tgt[i].x;
                        float ddy = tgt[j].y - tgt[i].y;
                        float ddz = tgt[j].z - tgt[i].z;
                        if(ddx * ddx + ddy * ddy + ddz * ddz > r2) continue;
                        cx += tgt[j].x; cy += tgt[j].y; cz += tgt[j].z; cnt++;
                    }
                }
        if(cnt < 5) continue;
        cx /= cnt; cy /= cnt; cz /= cnt;

        double cov[6] = {0, 0, 0, 0, 0, 0};
        for(int dx = -1; dx <= 1; ++dx)
            for(int dy = -1; dy <= 1; ++dy)
                for(int dz = -1; dz <= 1; ++dz) {
                    auto it2 = grid.find({k.x + dx, k.y + dy, k.z + dz});
                    if(it2 == grid.end()) continue;
                    for(int j : it2->second) {
                        double ex = tgt[j].x - cx;
                        double ey = tgt[j].y - cy;
                        double ez = tgt[j].z - cz;
                        if(ex * ex + ey * ey + ez * ez > r2) continue;
                        cov[0] += ex * ex; cov[1] += ey * ey; cov[2] += ez * ez;
                        cov[3] += ex * ey; cov[4] += ex * ez; cov[5] += ey * ez;
                    }
                }
        cv::Matx33d C(cov[0], cov[3], cov[4],
                      cov[3], cov[1], cov[5],
                      cov[4], cov[5], cov[2]);
        cv::Mat eVal, eVec;
        cv::eigen(cv::Mat(C), eVal, eVec);
        double l0 = eVal.at<double>(0);
        double l1 = eVal.at<double>(1);
        double l2 = eVal.at<double>(2);
        if(l0 < 1e-12) continue;
        cv::Vec3d n(eVec.at<double>(2, 0),
                    eVec.at<double>(2, 1),
                    eVec.at<double>(2, 2));
        double nl = std::sqrt(n.dot(n));
        if(nl < 1e-6) continue;
        n *= 1.0 / nl;
        double P = std::max(0.0, (l1 - l2) / l0);
        normals[i] = cv::Vec3f((float)n[0], (float)n[1], (float)n[2]);
        weights[i] = (float)(P * P);
        normalOk[i] = 1;
    }

    double wSum = 0.0;
    int wHigh = 0, wLow = 0;
    for(size_t i = 0; i < weights.size(); ++i) {
        if(!normalOk[i]) continue;
        wSum += weights[i];
        if(weights[i] > 0.5f) wHigh++;
        else if(weights[i] < 0.1f) wLow++;
    }
    std::cout << "    [ICP-P2L] target normals/weights: tgt=" << tgt.size()
              << " plane(w>0.5)=" << wHigh
              << " thin/noisy(w<0.1)=" << wLow
              << " sumW=" << std::fixed << std::setprecision(1) << wSum << std::endl;

    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> srcGrid;
    srcGrid.reserve(src.size() * 2);
    float srcInv = 1.0f / maxCorrDist;
    for(int i = 0; i < (int)src.size(); ++i) {
        srcGrid[{(int)std::floor(src[i].x * srcInv),
                 (int)std::floor(src[i].y * srcInv),
                 (int)std::floor(src[i].z * srcInv)}].push_back(i);
    }
    float srcR2 = maxCorrDist * maxCorrDist;
    std::vector<cv::Vec3f> srcNormals(src.size(), cv::Vec3f(0, 0, 0));
    std::vector<uint8_t> srcNormalOk(src.size(), 0);
    for(int i = 0; i < (int)src.size(); ++i) {
        VoxKey k{(int)std::floor(src[i].x * srcInv),
                 (int)std::floor(src[i].y * srcInv),
                 (int)std::floor(src[i].z * srcInv)};
        double cx = 0, cy = 0, cz = 0;
        int cnt = 0;
        for(int dx = -1; dx <= 1; ++dx)
            for(int dy = -1; dy <= 1; ++dy)
                for(int dz = -1; dz <= 1; ++dz) {
                    auto it2 = srcGrid.find({k.x + dx, k.y + dy, k.z + dz});
                    if(it2 == srcGrid.end()) continue;
                    for(int j : it2->second) {
                        float ddx = src[j].x - src[i].x;
                        float ddy = src[j].y - src[i].y;
                        float ddz = src[j].z - src[i].z;
                        if(ddx * ddx + ddy * ddy + ddz * ddz > srcR2) continue;
                        cx += src[j].x; cy += src[j].y; cz += src[j].z; cnt++;
                    }
                }
        if(cnt < 5) continue;
        cx /= cnt; cy /= cnt; cz /= cnt;
        double cov[6] = {0, 0, 0, 0, 0, 0};
        for(int dx = -1; dx <= 1; ++dx)
            for(int dy = -1; dy <= 1; ++dy)
                for(int dz = -1; dz <= 1; ++dz) {
                    auto it2 = srcGrid.find({k.x + dx, k.y + dy, k.z + dz});
                    if(it2 == srcGrid.end()) continue;
                    for(int j : it2->second) {
                        double ex = src[j].x - cx;
                        double ey = src[j].y - cy;
                        double ez = src[j].z - cz;
                        if(ex * ex + ey * ey + ez * ez > srcR2) continue;
                        cov[0] += ex * ex; cov[1] += ey * ey; cov[2] += ez * ez;
                        cov[3] += ex * ey; cov[4] += ex * ez; cov[5] += ey * ez;
                    }
                }
        double a = cov[0], b = cov[1], c = cov[2];
        double d = cov[3], e = cov[4], f = cov[5];
        double trace3 = (a + b + c) / 3.0;
        double shift = a + b + c + 1.0;
        double aa = a - shift, bb = b - shift, cc = c - shift;
        cv::Vec3d vk(1, 0, 0);
        for(int iter = 0; iter < 5; ++iter) {
            cv::Vec3d nv(aa * vk[0] + d * vk[1] + e * vk[2],
                         d * vk[0] + bb * vk[1] + f * vk[2],
                         e * vk[0] + f * vk[1] + cc * vk[2]);
            (void)trace3;
            double nl = std::sqrt(nv.dot(nv));
            if(nl < 1e-9) break;
            nv *= 1.0 / nl;
            vk = nv;
        }
        cv::Vec3f n((float)vk[0], (float)vk[1], (float)vk[2]);
        float nl = std::sqrt(n.dot(n));
        if(nl < 1e-6f) continue;
        srcNormals[i] = n * (1.0f / nl);
        srcNormalOk[i] = 1;
    }
    std::cout << "    [ICP-P2L] src normals ok="
              << std::count(srcNormalOk.begin(), srcNormalOk.end(), 1)
              << "/" << src.size() << std::endl;

    std::vector<PointXYZ> cur = src;
    int finalIter = maxIters;
    double lastMeanErr = 0.0;

    for(int it = 0; it < maxIters; ++it) {
        double M[36] = {0};
        double v[6] = {0};
        int pairs = 0;
        double sumSq = 0.0;

        for(size_t srcIdx = 0; srcIdx < cur.size(); ++srcIdx) {
            const auto &p = cur[srcIdx];
            VoxKey k{(int)std::floor(p.x * inv),
                     (int)std::floor(p.y * inv),
                     (int)std::floor(p.z * inv)};
            float bestD = r2;
            int bestIdx = -1;
            for(int dx = -1; dx <= 1; ++dx)
                for(int dy = -1; dy <= 1; ++dy)
                    for(int dz = -1; dz <= 1; ++dz) {
                        auto it2 = grid.find({k.x + dx, k.y + dy, k.z + dz});
                        if(it2 == grid.end()) continue;
                        for(int j : it2->second) {
                            float ddx = tgt[j].x - p.x;
                            float ddy = tgt[j].y - p.y;
                            float ddz = tgt[j].z - p.z;
                            float dist2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if(dist2 < bestD) {
                                bestD = dist2;
                                bestIdx = j;
                            }
                        }
                    }
            if(bestIdx < 0 || !normalOk[bestIdx]) continue;

            double w = (double)weights[bestIdx];
            if(srcIdx < srcNormals.size() && srcNormalOk[srcIdx]) {
                float ndot = std::abs(srcNormals[srcIdx].dot(normals[bestIdx]));
                w *= (ndot * ndot);
            }
            if(w < 1e-3) continue;

            const auto &q = tgt[bestIdx];
            const auto &n = normals[bestIdx];
            double a0 = p.y * n[2] - p.z * n[1];
            double a1 = p.z * n[0] - p.x * n[2];
            double a2 = p.x * n[1] - p.y * n[0];
            double a3 = n[0], a4 = n[1], a5 = n[2];
            double bi = (q.x - p.x) * n[0] + (q.y - p.y) * n[1] + (q.z - p.z) * n[2];
            double A[6] = {a0, a1, a2, a3, a4, a5};
            for(int r = 0; r < 6; ++r) {
                v[r] += w * A[r] * bi;
                for(int col = 0; col < 6; ++col) M[r * 6 + col] += w * A[r] * A[col];
            }
            pairs++;
            sumSq += w * bi * bi;
        }

        if(pairs < 100) {
            std::cout << "    [ICP-P2L] iter " << it
                      << " too few pairs (" << pairs << "), stop" << std::endl;
            finalIter = it;
            break;
        }
        lastMeanErr = std::sqrt(sumSq / pairs);

        cv::Mat Mmat(6, 6, CV_64F, M);
        cv::Mat vmat(6, 1, CV_64F, v);
        cv::Mat xmat;
        if(!cv::solve(Mmat, vmat, xmat, cv::DECOMP_CHOLESKY)) {
            cv::solve(Mmat, vmat, xmat, cv::DECOMP_SVD);
        }

        cv::Vec3d omega(xmat.at<double>(0), xmat.at<double>(1), xmat.at<double>(2));
        cv::Vec3d tVec(xmat.at<double>(3), xmat.at<double>(4), xmat.at<double>(5));
        cv::Mat omegaMat = (cv::Mat_<double>(3, 1) << omega[0], omega[1], omega[2]);
        cv::Mat Rmat;
        cv::Rodrigues(omegaMat, Rmat);

        cv::Matx44f delta = cv::Matx44f::eye();
        for(int r = 0; r < 3; ++r)
            for(int col = 0; col < 3; ++col)
                delta(r, col) = (float)Rmat.at<double>(r, col);
        delta(0, 3) = (float)tVec[0];
        delta(1, 3) = (float)tVec[1];
        delta(2, 3) = (float)tVec[2];

        cur = transformPointCloud(cur, delta);
        T_total = delta * T_total;

        float txLen = std::sqrt((float)(tVec[0] * tVec[0] + tVec[1] * tVec[1] + tVec[2] * tVec[2]));
        float ang = (float)std::sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]);
        if(txLen < transTol && ang < rotTol) {
            finalIter = it + 1;
            break;
        }
    }

    std::cout << "    [ICP-P2L] iters=" << finalIter
              << " meanErr=" << std::fixed << std::setprecision(5) << lastMeanErr << " m"
              << " T=(" << T_total(0, 3) << ", " << T_total(1, 3) << ", " << T_total(2, 3) << ")"
              << std::endl;
    return T_total;
}

static std::vector<PointXYZ> extractLargestCluster(const std::vector<PointXYZ> &pts) {
    if(pts.empty()) return pts;

    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> grid;
    grid.reserve(pts.size() * 2);
    float inv = 1.0f / CLUSTER_TOLERANCE;
    for(int i = 0; i < (int)pts.size(); ++i) {
        grid[{(int)std::floor(pts[i].x * inv),
              (int)std::floor(pts[i].y * inv),
              (int)std::floor(pts[i].z * inv)}].push_back(i);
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
        grid[{(int)std::floor(pts[i].x * inv),
              (int)std::floor(pts[i].y * inv),
              (int)std::floor(pts[i].z * inv)}].push_back(i);
    }

    std::vector<float> meanDist(pts.size(), 1e30f);
    std::vector<float> dists;
    dists.reserve(128);
    for(int i = 0; i < (int)pts.size(); ++i) {
        VoxKey sv{(int)std::floor(pts[i].x * inv),
                  (int)std::floor(pts[i].y * inv),
                  (int)std::floor(pts[i].z * inv)};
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
    std::cout << "    [SOR] mu=" << mu << " sig=" << sig << " th=" << th
              << " removed=" << removed << " kept=" << out.size() << std::endl;
    return out;
}

int main(int argc, char **argv) {
    if(argc < 2) {
        std::cout << "Usage:\n  K4AOfflineICPProcess.exe <capture_dir> [frame_index]\n";
        return 0;
    }

    std::string captureDir = argv[1];
    std::string frame = argc >= 3 ? argv[2] : "00000";
    if(frame.find(".pcd") != std::string::npos) frame = frame.substr(0, frame.find(".pcd"));

    loadCrop(resolvePickingFile(captureDir, frame));

    std::vector<std::string> sns = {SN_SLAVE_2, SN_SLAVE_1, SN_MASTER};
    int refIdx = -1;
    std::vector<std::vector<PointXYZ>> pigPerCam(sns.size());
    for(size_t i = 0; i < sns.size(); ++i) {
        if(sns[i] == SN_MASTER) refIdx = (int)i;
        std::string p = joinPath(joinPath(joinPath(captureDir, sns[i]), "pointcloud_registered"),
                                 frame + ".pcd");
        std::vector<PointXYZ> reg;
        if(!loadPCD(p, reg)) return -1;
        std::cout << "[Input] " << sns[i] << " " << p
                  << " registered=" << reg.size() << std::endl;

        auto crop = cropAABB(reg);
        auto noGround = removeGround(crop);
        auto sparse = sparseFilter(noGround);
        auto clean = edgeFlap(sparse);
        pigPerCam[i] = extractLargestCluster(clean);
        std::cout << "  [PreICP] " << sns[i]
                  << " crop=" << crop.size()
                  << " noplane=" << noGround.size()
                  << " sparse=" << sparse.size()
                  << " edge=" << clean.size()
                  << " largest=" << pigPerCam[i].size() << std::endl;

        savePCD(joinPath(joinPath(joinPath(captureDir, sns[i]), "pointcloud_registered"),
                         frame + "_preicp_noedge.pcd"), sparse);
        savePCD(joinPath(joinPath(joinPath(captureDir, sns[i]), "pointcloud_registered"),
                         frame + "_preicp_clean.pcd"), pigPerCam[i]);
    }
    if(refIdx < 0) refIdx = 0;

    std::vector<cv::Matx44f> icpDelta(sns.size(), cv::Matx44f::eye());
    for(int rnd = 0; rnd < ICP_JOINT_ROUNDS; ++rnd) {
        float corrDist = ICP_JOINT_CORR_SCHEDULE[rnd];
        std::cout << "[A-only ICP] Round " << (rnd + 1) << "/" << ICP_JOINT_ROUNDS
                  << " corrDist=" << corrDist * 1000.0f << "mm" << std::endl;
        bool allConv = true;
        for(size_t i = 0; i < sns.size(); ++i) {
            if((int)i == refIdx || pigPerCam[i].empty()) continue;

            const std::vector<PointXYZ> &tgt = pigPerCam[refIdx];

            const int ICP_STRIDE = 2;
            std::vector<PointXYZ> srcSub, tgtSub;
            srcSub.reserve(pigPerCam[i].size() / ICP_STRIDE + 1);
            tgtSub.reserve(tgt.size() / ICP_STRIDE + 1);
            for(size_t si = 0; si < pigPerCam[i].size(); si += ICP_STRIDE) srcSub.push_back(pigPerCam[i][si]);
            for(size_t ti = 0; ti < tgt.size(); ti += ICP_STRIDE) tgtSub.push_back(tgt[ti]);

            std::cout << "  [A-only ICP] " << sns[i] << " -> " << sns[refIdx]
                      << " src=" << pigPerCam[i].size() << "->" << srcSub.size()
                      << " tgt=" << tgt.size() << "->" << tgtSub.size() << std::endl;

            cv::Matx44f delta = runICP(srcSub, tgtSub, corrDist,
                                       ICP_MAX_ITERS, ICP_TRANS_TOL, ICP_ROT_TOL);
            cv::Matx33f R_icp;
            for(int r = 0; r < 3; ++r)
                for(int c = 0; c < 3; ++c)
                    R_icp(r, c) = delta(r, c);
            cv::Matx33f I = cv::Matx33f::eye();
            float alpha = 0.70f;
            cv::Matx44f deltaT = cv::Matx44f::eye();
            for(int r = 0; r < 3; ++r)
                for(int c = 0; c < 3; ++c)
                    deltaT(r, c) = I(r, c) * (1.0f - alpha) + R_icp(r, c) * alpha;
            deltaT(0, 3) = delta(0, 3);
            deltaT(1, 3) = delta(1, 3);
            deltaT(2, 3) = delta(2, 3);
            deltaT = clampDeltaTransform(deltaT, ICP_MAX_APPLY_TRANSLATION, ICP_MAX_APPLY_ROTATION);

            pigPerCam[i] = transformPointCloud(pigPerCam[i], deltaT);
            icpDelta[i] = deltaT * icpDelta[i];

            float dt = std::sqrt(deltaT(0, 3) * deltaT(0, 3) +
                                 deltaT(1, 3) * deltaT(1, 3) +
                                 deltaT(2, 3) * deltaT(2, 3));
            float trR = deltaT(0, 0) + deltaT(1, 1) + deltaT(2, 2);
            float dr = std::acos(std::max(-1.0f, std::min(1.0f, (trR - 1.0f) * 0.5f)));
            std::cout << "  [A-only ICP] " << sns[i]
                      << " applied dt=" << dt << "m dr=" << dr << "rad" << std::endl;
            if(dt > ICP_JOINT_CONV_T || dr > ICP_JOINT_CONV_R) allConv = false;
        }
        if(allConv) {
            std::cout << "[A-only ICP] all slave deltas converged, stop" << std::endl;
            break;
        }
    }

    std::string mergedDir = joinPath(captureDir, "merged");
    ensureDir(mergedDir);
    for(size_t i = 0; i < sns.size(); ++i) {
        auto postIcpEdge = edgeFlap(pigPerCam[i]);
        pigPerCam[i] = postIcpEdge;
        std::string out = joinPath(joinPath(joinPath(captureDir, sns[i]), "pointcloud_registered"),
                                   frame + "_preicp_noedge_aonly_icp.pcd");
        savePCD(out, pigPerCam[i]);
        savePCD(joinPath(joinPath(joinPath(captureDir, sns[i]), "pointcloud_registered"),
                         frame + "_preicp_clean_aonly_icp_postedge.pcd"), pigPerCam[i]);
    }

    std::vector<PointXYZ> merged;
    size_t total = 0;
    for(const auto &v : pigPerCam) total += v.size();
    merged.reserve(total);
    for(const auto &v : pigPerCam) merged.insert(merged.end(), v.begin(), v.end());
    savePCD(joinPath(mergedDir, frame + "_merged_aonly_icp_clamped_noedge.pcd"), merged);

    auto postEdge = edgeFlap(merged);
    savePCD(joinPath(mergedDir, frame + "_merged_aonly_icp_clamped_post_edge.pcd"), postEdge);

    auto pig = extractLargestCluster(postEdge);
    savePCD(joinPath(mergedDir, frame + "_merged_aonly_icp_clamped_post_edge_pig.pcd"), pig);
    auto pigSor = sorFilter(pig);
    savePCD(joinPath(mergedDir, frame + "_merged_aonly_icp_clamped_post_edge_pig_sor.pcd"), pigSor);

    std::ofstream out(joinPath(mergedDir, frame + "_offline_aonly_icp_clamped_summary.txt"));
    out << "frame=" << frame << "\n";
    out << "parameters: A-only point-to-plane ICP, target=CL87B53001A, corr=0.008m, max_iters=25, stride=2, rotation_alpha=0.70\n";
    out << "clamp: max_translation=" << ICP_MAX_APPLY_TRANSLATION
        << " max_rotation_rad=" << ICP_MAX_APPLY_ROTATION << "\n";
    out << "pre_icp: registered -> ROI crop -> ground removal -> sparse filter -> edge flap -> largest cluster\n";
    out << "post_icp: per-camera edge flap -> merge -> edge flap -> largest cluster -> SOR\n";
    out << "cluster_tolerance=" << CLUSTER_TOLERANCE << " cluster_min=" << CLUSTER_MIN_SIZE << "\n";
    out << "sor_k=" << SOR_K << " sor_alpha=" << SOR_ALPHA << " sor_radius=" << SOR_SEARCH_RADIUS << "\n";
    for(size_t i = 0; i < sns.size(); ++i) {
        out << sns[i] << " icp_delta:\n";
        const auto &M = icpDelta[i];
        for(int r = 0; r < 4; ++r) {
            out << M(r, 0) << " " << M(r, 1) << " " << M(r, 2) << " " << M(r, 3) << "\n";
        }
    }
    out << "merged_aonly_icp_clamped_noedge=" << merged.size() << "\n";
    out << "merged_aonly_icp_clamped_post_edge=" << postEdge.size() << "\n";
    out << "merged_aonly_icp_clamped_post_edge_pig=" << pig.size() << "\n";
    out << "merged_aonly_icp_clamped_post_edge_pig_sor=" << pigSor.size() << "\n";
    out.close();

    std::cout << "[Done] merged_aonly_icp_clamped_noedge=" << merged.size()
              << " post_edge=" << postEdge.size()
              << " pig=" << pig.size()
              << " sor=" << pigSor.size()
              << std::endl;
    return 0;
}
