/**
 * MultiDeviceSyncK4A_Burst720P — K4A Wrapper 硬件同步采集
 * 独立 720P RGB 对照版本：depth/IR 保持 640x576，color 降到 1280x720 MJPG。
 * 用于验证 RGB 分辨率/USB 带宽变化对 burst 同步采集稳定性的影响。
 */

#include <k4a/k4a.h>
#include <opencv2/opencv.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <process.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ================= 用户配置 =================
const std::string SN_MASTER  = "CL87B53001A";
const std::string SN_SLAVE_1 = "CL87B53003Z";
const std::string SN_SLAVE_2 = "CL87B53003T";
const std::string TRANSFORM_FILE = "C:/Users/Guadalajara/Desktop/rotated_new.txt";
const std::string PICKING_FILE  = "C:/Users/Guadalajara/Desktop/picking_list.txt";
#define SAVE_DIR_ROOT "data"

// AABB 裁剪 (世界坐标系，米)
static float CROP_X_MIN = -1.0f, CROP_X_MAX = 1.0f;
static float CROP_Y_MIN = -1.0f, CROP_Y_MAX = 1.0f;
static float CROP_Z_MIN = -0.05f, CROP_Z_MAX = 1.0f;

// 地面移除 (RANSAC 多轮迭代)
const float GROUND_DIST_THRESH      = 0.010f;
const int   GROUND_RANSAC_ITERS     = 800;
const float GROUND_BOTTOM_RATIO     = 0.30f;
const float GROUND_MIN_ABS_NZ       = 0.85f;
const float GROUND_EXTRA_CLIP       = 0.005f;
const int   GROUND_MAX_PASSES       = 1;
const float GROUND_MIN_INLIER_RATIO = 0.25f;
const float GROUND_MAX_BAND         = 0.04f;  // narrowed from 0.10: only scan ~4cm above ground, protect pig body

// 稀疏滤波
const float SPARSE_VOXEL_SIZE    = 0.020f;
const int   SPARSE_MIN_NEIGHBORS = 80;

// 聚类
const float CLUSTER_TOLERANCE = 0.020f;
const int   CLUSTER_MIN_SIZE  = 2000;

// SOR
const int   SOR_K             = 16;
const float SOR_ALPHA         = 3.5f;
const float SOR_SEARCH_RADIUS = 0.025f;

// Edge Flap
const int   EDGEFLAP_K       = 40;
const float EDGEFLAP_THRESH  = 0.35f;

// K4A 硬件时间同步参数
const int      SYNC_CAPTURE_TIMEOUT_MS = 3000;
const int      SYNC_MAX_PAIR_ATTEMPTS  = 30;
const int      SYNC_MATCH_WINDOW_FRAMES = 8;  // 每台缓存多帧，再找时间戳最接近的一组三帧
const int      SYNC_MATCH_ROUNDS        = 5;
const int      BURST_SYNC_TEST_FRAMES   = 30;
const int64_t  SYNC_MAX_DRIFT_US       = 1000; // 超过 1ms 不保存，说明不是同一同步窗口
const int64_t  SYNC_GOOD_DRIFT_US      = 200;  // 200us 内认为同步质量很好
static int     g_lastSyncWindowFrames[3] = {0, 0, 0};

// ================= 全局状态 =================
static bool g_running = true;
BOOL WINAPI ConsoleHandler(DWORD s) {
    if (s == CTRL_C_EVENT || s == CTRL_CLOSE_EVENT) { g_running = false; return TRUE; }
    return FALSE;
}

static void ensureDir(const std::string &path) { _mkdir(path.c_str()); }

static std::string exeDir() {
    char path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
    std::string s(path, n);
    size_t slash = s.find_last_of("/\\");
    return slash == std::string::npos ? "." : s.substr(0, slash);
}

static bool isAbsolutePath(const std::string &path) {
    return (path.size() > 2 && path[1] == ':') ||
           (path.size() > 1 && path[0] == '\\' && path[1] == '\\');
}

static std::string toAbsoluteFromExeDir(const std::string &path) {
    return isAbsolutePath(path) ? path : exeDir() + "\\" + path;
}

struct SavedK4ACalibrationHeader {
    char magic[16];
    uint32_t version;
    uint32_t structSize;
    int32_t depthMode;
    int32_t colorResolution;
};

static bool saveK4ACalibration(const std::string &captureDir,
                               const std::string &sn,
                               const k4a_calibration_t &cal,
                               k4a_depth_mode_t depthMode,
                               k4a_color_resolution_t colorResolution) {
    std::string calibDir = captureDir + "/calibration";
    ensureDir(calibDir);

    SavedK4ACalibrationHeader header = {};
    std::memcpy(header.magic, "K4ACALIB_V1", 11);
    header.version = 1;
    header.structSize = static_cast<uint32_t>(sizeof(k4a_calibration_t));
    header.depthMode = static_cast<int32_t>(depthMode);
    header.colorResolution = static_cast<int32_t>(colorResolution);

    std::string binPath = calibDir + "/" + sn + "_k4a_calibration.bin";
    std::ofstream out(binPath, std::ios::binary);
    if(!out) return false;
    out.write(reinterpret_cast<const char *>(&header), sizeof(header));
    out.write(reinterpret_cast<const char *>(&cal), sizeof(cal));
    out.close();

    std::ofstream meta(calibDir + "/" + sn + "_k4a_calibration.txt");
    if(meta) {
        meta << "sn=" << sn << "\n"
             << "depth_mode=" << header.depthMode << "\n"
             << "color_resolution=" << header.colorResolution << "\n"
             << "k4a_calibration_t_size=" << header.structSize << "\n";
    }
    return true;
}

static std::string currentTimestamp() {
    SYSTEMTIME st; GetLocalTime(&st);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d",
                  st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    return buf;
}

static std::string formatIndex(uint64_t idx) {
    std::stringstream ss;
    ss << std::setw(5) << std::setfill('0') << idx;
    return ss.str();
}

static const char *syncModeName(k4a_wired_sync_mode_t mode) {
    switch(mode) {
    case K4A_WIRED_SYNC_MODE_STANDALONE:  return "STANDALONE";
    case K4A_WIRED_SYNC_MODE_MASTER:      return "MASTER";
    case K4A_WIRED_SYNC_MODE_SUBORDINATE: return "SUBORDINATE";
    default:                              return "UNKNOWN";
    }
}

static const char *waitResultName(k4a_wait_result_t result) {
    switch(result) {
    case K4A_WAIT_RESULT_SUCCEEDED: return "SUCCEEDED";
    case K4A_WAIT_RESULT_FAILED:    return "FAILED";
    case K4A_WAIT_RESULT_TIMEOUT:   return "TIMEOUT";
    default:                        return "UNKNOWN";
    }
}

static void releaseCaptures(k4a_capture_t caps[3]) {
    for(int i = 0; i < 3; ++i) {
        if(caps[i]) {
            k4a_capture_release(caps[i]);
            caps[i] = nullptr;
        }
    }
}

static void flushCaptureQueue(k4a_device_t dev, const std::string &sn) {
    int n = 0;
    while(n < 300) {
        k4a_capture_t oldCap = nullptr;
        if(k4a_device_get_capture(dev, &oldCap, 0) != K4A_WAIT_RESULT_SUCCEEDED) break;
        if(oldCap) k4a_capture_release(oldCap);
        ++n;
    }
    std::cout << "  [Drain] " << sn << " flushed " << n;
    if(n >= 300) std::cout << " (HIT LIMIT!)";
    std::cout << std::endl;
}

static uint64_t depthTimestampUs(k4a_capture_t cap) {
    if(!cap) return 0;
    k4a_image_t depth = k4a_capture_get_depth_image(cap);
    if(!depth) return 0;
    uint64_t ts = k4a_image_get_device_timestamp_usec(depth);
    k4a_image_release(depth);
    return ts;
}

static uint64_t depthSystemTimestampNs(k4a_capture_t cap) {
    if(!cap) return 0;
    k4a_image_t depth = k4a_capture_get_depth_image(cap);
    if(!depth) return 0;
    uint64_t ts = k4a_image_get_system_timestamp_nsec(depth);
    k4a_image_release(depth);
    return ts;
}

static int64_t timestampDriftUs(const uint64_t ts[3]) {
    uint64_t mn = std::min(ts[0], std::min(ts[1], ts[2]));
    uint64_t mx = std::max(ts[0], std::max(ts[1], ts[2]));
    return static_cast<int64_t>(mx - mn);
}

struct SyncFrameCandidate {
    k4a_capture_t cap = nullptr;
    uint64_t depthTsUs = 0;
    uint64_t depthSysTsNs = 0;
};

static void releaseCandidateWindows(std::vector<SyncFrameCandidate> windows[3],
                                    const SyncFrameCandidate *keep[3] = nullptr) {
    for(int cam = 0; cam < 3; ++cam) {
        for(auto &f : windows[cam]) {
            if(f.cap && (!keep || &f != keep[cam])) {
                k4a_capture_release(f.cap);
                f.cap = nullptr;
            }
        }
        windows[cam].clear();
    }
}

static void collectDepthCandidates(k4a_device_t dev,
                                   const std::string &sn,
                                   std::vector<SyncFrameCandidate> &out) {
    out.clear();
    out.reserve(SYNC_MATCH_WINDOW_FRAMES);
    int noDepth = 0;
    for(int n = 0; n < SYNC_MATCH_WINDOW_FRAMES; ++n) {
        k4a_capture_t cap = nullptr;
        k4a_wait_result_t wr = k4a_device_get_capture(dev, &cap, SYNC_CAPTURE_TIMEOUT_MS);
        if(wr != K4A_WAIT_RESULT_SUCCEEDED || !cap) {
            std::cout << "  [SyncWindow] " << sn << " got " << out.size()
                      << "/" << SYNC_MATCH_WINDOW_FRAMES << " depth frames"
                      << ", last_wait=" << waitResultName(wr)
                      << ", no_depth_capture=" << noDepth << std::endl;
            break;
        }

        uint64_t ts = depthTimestampUs(cap);
        uint64_t sysTs = depthSystemTimestampNs(cap);
        if(ts == 0) {
            ++noDepth;
            k4a_capture_release(cap);
            continue;
        }
        out.push_back({cap, ts, sysTs});
    }
}

static bool getStrictSyncedCaptureSet(k4a_device_t devs[3],
                                      const std::string sns[3],
                                      k4a_capture_t caps[3],
                                      uint64_t depthTsUs[3],
                                      uint64_t depthSysTsNs[3],
                                      int64_t &driftUs) {
    releaseCaptures(caps);
    std::fill(depthTsUs, depthTsUs + 3, 0);
    std::fill(depthSysTsNs, depthSysTsNs + 3, 0);
    std::fill(g_lastSyncWindowFrames, g_lastSyncWindowFrames + 3, 0);
    driftUs = 0;

    for(int round = 0; round < SYNC_MATCH_ROUNDS; ++round) {
        std::vector<SyncFrameCandidate> windows[3];
        for(int i = 0; i < 3; ++i) collectDepthCandidates(devs[i], sns[i], windows[i]);
        for(int i = 0; i < 3; ++i) g_lastSyncWindowFrames[i] = static_cast<int>(windows[i].size());

        if(windows[0].empty() || windows[1].empty() || windows[2].empty()) {
            std::cout << "  [Sync] window " << round << " insufficient depth frames" << std::endl;
            releaseCandidateWindows(windows);
            continue;
        }

        int bestIdx[3] = {-1, -1, -1};
        int64_t bestDrift = INT64_MAX;
        for(size_t a = 0; a < windows[0].size(); ++a) {
            for(size_t b = 0; b < windows[1].size(); ++b) {
                for(size_t c = 0; c < windows[2].size(); ++c) {
                    uint64_t ts[3] = {
                        windows[0][a].depthTsUs,
                        windows[1][b].depthTsUs,
                        windows[2][c].depthTsUs
                    };
                    int64_t d = timestampDriftUs(ts);
                    if(d < bestDrift) {
                        bestDrift = d;
                        bestIdx[0] = static_cast<int>(a);
                        bestIdx[1] = static_cast<int>(b);
                        bestIdx[2] = static_cast<int>(c);
                    }
                }
            }
        }

        driftUs = bestDrift;
        depthTsUs[0] = windows[0][bestIdx[0]].depthTsUs;
        depthTsUs[1] = windows[1][bestIdx[1]].depthTsUs;
        depthTsUs[2] = windows[2][bestIdx[2]].depthTsUs;

        std::cout << "  [Sync] window " << round
                  << " frames=(" << windows[0].size() << "," << windows[1].size() << "," << windows[2].size() << ")"
                  << " bestIdx=(" << bestIdx[0] << "," << bestIdx[1] << "," << bestIdx[2] << ")"
                  << " ts=(" << depthTsUs[0] << "," << depthTsUs[1] << "," << depthTsUs[2] << ")"
                  << " drift=" << driftUs << "us";
        if(driftUs <= SYNC_GOOD_DRIFT_US) std::cout << "  SYNCED";
        else if(driftUs <= SYNC_MAX_DRIFT_US) std::cout << "  ACCEPT";
        else std::cout << "  REJECT";
        std::cout << std::endl;

        if(driftUs <= SYNC_MAX_DRIFT_US) {
            const SyncFrameCandidate *keep[3] = {
                &windows[0][bestIdx[0]],
                &windows[1][bestIdx[1]],
                &windows[2][bestIdx[2]]
            };
            for(int i = 0; i < 3; ++i) {
                caps[i] = keep[i]->cap;
                depthTsUs[i] = keep[i]->depthTsUs;
                depthSysTsNs[i] = keep[i]->depthSysTsNs;
            }
            releaseCandidateWindows(windows, keep);
            return true;
        }

        releaseCandidateWindows(windows);
    }

    releaseCaptures(caps);
    return false;
}

// ================= 数据结构 =================
struct PointXYZ { float x, y, z; };
struct VoxKey {
    int x, y, z;
    bool operator==(const VoxKey &o) const { return x == o.x && y == o.y && z == o.z; }
};
struct VoxKeyHash {
    size_t operator()(const VoxKey &v) const {
        return (size_t)((uint32_t)v.x * 73856093u) ^ (size_t)((uint32_t)v.y * 19349663u)
               ^ (size_t)((uint32_t)v.z * 83492791u);
    }
};

// ================= 裁剪框 & 外参 =================
static void loadCrop(const std::string &path) {
    std::ifstream in(path);
    if (!in) return;
    std::vector<cv::Point3f> pts(5);
    bool hasPoint[5] = {false, false, false, false, false};
    std::string line;
    while (std::getline(in, line)) {
        int idx = -1;
        float x, y, z;
        if (sscanf(line.c_str(), "Point #%d,%f,%f,%f", &idx, &x, &y, &z) == 4 &&
            idx >= 0 && idx < 5) {
            pts[idx] = cv::Point3f(x, y, z);
            hasPoint[idx] = true;
        }
    }
    for (int i = 0; i < 5; ++i) {
        if (!hasPoint[i]) {
            std::cerr << "[Crop] Missing Point #" << i << " in " << path
                      << ", using previous crop defaults." << std::endl;
            return;
        }
    }

    // picking_list rule:
    // Point #0/#1 -> X range, Point #2/#3 -> Y range, Point #4 -> Z upper bound.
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

static std::unordered_map<std::string, cv::Matx44f> g_transforms;

static bool loadTransforms(const std::string &path) {
    std::ifstream in(path);
    if (!in) return false;
    g_transforms.clear();
    std::string curSN, line;
    std::vector<cv::Vec4f> rows;

    auto flush = [&]() {
        if (curSN.empty() || rows.size() != 4) { rows.clear(); return; }
        cv::Matx44f M;
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                M(r, c) = rows[r][c];
        auto it = g_transforms.find(curSN);
        if (it == g_transforms.end()) g_transforms[curSN] = M;
        else g_transforms[curSN] = M * it->second;
        rows.clear();
    };

    while (std::getline(in, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        size_t b = line.find_last_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        std::string t = line.substr(a, b - a + 1);
        if (!t.empty() && std::isalpha((unsigned char)t[0]) && t.find('[') == std::string::npos) {
            flush(); curSN = t; continue;
        }
        cv::Vec4f r;
        std::istringstream iss(line);
        if (iss >> r[0] >> r[1] >> r[2] >> r[3]) rows.push_back(r);
        if (rows.size() == 4) flush();
    }
    flush();
    std::cout << "[Transforms] loaded " << g_transforms.size() << " cameras" << std::endl;
    for (auto &kv : g_transforms) {
        std::cout << "  " << kv.first << " t=(" << kv.second(0,3) << "," << kv.second(1,3) << "," << kv.second(2,3) << ")" << std::endl;
    }
    return true;
}

static cv::Matx44f getWorldTransform(const std::string &sn) {
    auto it = g_transforms.find(sn);
    return (it != g_transforms.end()) ? it->second : cv::Matx44f::eye();
}

static void saveTransformsSnapshot(const std::string &path) {
    std::ofstream out(path);
    if (!out) return;
    out << "# transforms used for this capture\n";
    for (auto &kv : g_transforms) {
        out << kv.first << "\n";
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) out << std::fixed << std::setprecision(9) << kv.second(r, c) << " ";
            out << "\n";
        }
    }
}

// ================= K4A → 本地点云 =================
static std::vector<PointXYZ> k4aToPoints(k4a_image_t dimg, k4a_transformation_t trans) {
    std::vector<PointXYZ> pts;
    int w = k4a_image_get_width_pixels(dimg), h = k4a_image_get_height_pixels(dimg);
    k4a_image_t xyz = nullptr;
    if (k4a_image_create(K4A_IMAGE_FORMAT_CUSTOM, w, h, w * 3 * sizeof(int16_t), &xyz) != K4A_RESULT_SUCCEEDED)
        return pts;
    if (k4a_transformation_depth_image_to_point_cloud(trans, dimg, K4A_CALIBRATION_TYPE_DEPTH, xyz) != K4A_RESULT_SUCCEEDED) {
        k4a_image_release(xyz); return pts;
    }
    int16_t *d = (int16_t*)k4a_image_get_buffer(xyz);
    pts.reserve(w * h / 2);
    for (int i = 0; i < w * h; i++) {
        float x = d[i*3+0] * 0.001f, y = d[i*3+1] * 0.001f, z = d[i*3+2] * 0.001f;
        if (z > 0 && z < 8 && std::isfinite(x)) pts.push_back({x, y, z});
    }
    k4a_image_release(xyz);
    return pts;
}

// ================= 坐标变换 =================
static PointXYZ xformPt(const PointXYZ &p, const cv::Matx44f &T) {
    return {
        T(0,0)*p.x + T(0,1)*p.y + T(0,2)*p.z + T(0,3),
        T(1,0)*p.x + T(1,1)*p.y + T(1,2)*p.z + T(1,3),
        T(2,0)*p.x + T(2,1)*p.y + T(2,2)*p.z + T(2,3)
    };
}

static std::vector<PointXYZ> xformCloud(const std::vector<PointXYZ> &pts, const cv::Matx44f &T) {
    std::vector<PointXYZ> out; out.reserve(pts.size());
    for (auto &p : pts) out.push_back(xformPt(p, T));
    return out;
}

// ================= AABB 裁剪 =================
static std::vector<PointXYZ> cropAABB(const std::vector<PointXYZ> &pts) {
    std::vector<PointXYZ> out; out.reserve(pts.size() / 2);
    for (auto &p : pts)
        if (p.x >= CROP_X_MIN && p.x <= CROP_X_MAX &&
            p.y >= CROP_Y_MIN && p.y <= CROP_Y_MAX &&
            p.z >= CROP_Z_MIN && p.z <= CROP_Z_MAX)
            out.push_back(p);
    return out;
}

// ================= 地面移除 (对齐 640 多轮 RANSAC) =================
static int fitHorizontalPlaneRANSAC(const std::vector<PointXYZ> &slice,
                                     float distThresh, int maxIters, float minAbsNz,
                                     uint32_t seed, float outN[4], int &accepted) {
    accepted = 0;
    outN[0] = 0; outN[1] = 0; outN[2] = 1; outN[3] = 0;
    if (slice.size() < 50) return 0;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> pick(0, slice.size() - 1);
    int bestCount = 0;
    for (int it = 0; it < maxIters; ++it) {
        size_t i = pick(rng), j = pick(rng), k = pick(rng);
        if (i == j || j == k || i == k) continue;
        const PointXYZ &p1 = slice[i], &p2 = slice[j], &p3 = slice[k];
        float ux = p2.x - p1.x, uy = p2.y - p1.y, uz = p2.z - p1.z;
        float vx = p3.x - p1.x, vy = p3.y - p1.y, vz = p3.z - p1.z;
        float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        float nl = std::sqrt(nx*nx + ny*ny + nz*nz);
        if (nl < 1e-6f) continue;
        nx /= nl; ny /= nl; nz /= nl;
        if (std::fabs(nz) < minAbsNz) continue;
        if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
        accepted++;
        float d = -(nx * p1.x + ny * p1.y + nz * p1.z);
        int count = 0;
        for (auto &p : slice) {
            if (std::fabs(nx*p.x + ny*p.y + nz*p.z + d) < distThresh) count++;
        }
        if (count > bestCount) {
            bestCount = count;
            outN[0] = nx; outN[1] = ny; outN[2] = nz; outN[3] = d;
        }
    }
    return bestCount;
}

static std::vector<PointXYZ> removeGround(const std::vector<PointXYZ> &pts) {
    if (pts.empty()) return pts;

    std::vector<float> zs; zs.reserve(pts.size());
    for (auto &p : pts) zs.push_back(p.z);
    std::sort(zs.begin(), zs.end());
    float medianZ    = zs[zs.size() / 2];
    float rawAbsZmin = zs.front();
    size_t idx1pct   = (size_t)std::max<ptrdiff_t>(0, (ptrdiff_t)(zs.size() * 0.01));
    float absZmin    = zs[idx1pct];
    int   outliers   = (int)idx1pct;
    const float zHigh = absZmin + GROUND_MAX_BAND;

    std::cout << "    [Ground] medianZ=" << std::fixed << std::setprecision(3) << medianZ
              << "  rawMinZ=" << rawAbsZmin << "  absZmin(p1%)=" << absZmin
              << "  zHigh=" << zHigh << "  pts=" << pts.size() << std::endl;

    std::vector<PointXYZ> current = pts;
    for (int pass = 1; pass <= GROUND_MAX_PASSES; ++pass) {
        if (current.size() < 200) break;

        float zmin = 1e30f, zmax = -1e30f;
        for (auto &p : current) { zmin = std::min(zmin, p.z); zmax = std::max(zmax, p.z); }

        float zCutByRatio = zmin + (zmax - zmin) * GROUND_BOTTOM_RATIO;
        float zCut = std::min(zCutByRatio, zHigh);
        if (zCut <= zmin) break;

        std::vector<PointXYZ> slice;
        slice.reserve(current.size() / 3);
        for (auto &p : current) if (p.z <= zCut) slice.push_back(p);
        if (slice.size() < 100) break;

        float N[4]; int accepted = 0;
        int inlierN = fitHorizontalPlaneRANSAC(slice, GROUND_DIST_THRESH, GROUND_RANSAC_ITERS,
                                                GROUND_MIN_ABS_NZ, 42u + (uint32_t)pass, N, accepted);
        float ratio = (float)inlierN / (float)slice.size();

        float mx = 0, my = 0;
        for (auto &p : slice) { mx += p.x; my += p.y; }
        mx /= slice.size(); my /= slice.size();
        float planeZ = (std::fabs(N[2]) > 1e-6f) ? -(N[0]*mx + N[1]*my + N[3]) / N[2] : 0.0f;

        std::cout << "    [Ground pass " << pass << "] remain=" << current.size()
                  << " slice=" << slice.size() << " zmin=" << zmin << " zCut=" << zCut
                  << " planeZ=" << planeZ << " inliers=" << inlierN
                  << "(" << std::setprecision(1) << ratio*100.f << "%)" << std::endl;

        if (accepted == 0 || ratio < GROUND_MIN_INLIER_RATIO) break;
        if (planeZ > zHigh) break;

        std::vector<PointXYZ> kept; kept.reserve(current.size());
        int removed = 0;
        for (auto &p : current) {
            float sdist = N[0]*p.x + N[1]*p.y + N[2]*p.z + N[3];
            if (sdist < GROUND_DIST_THRESH + GROUND_EXTRA_CLIP) { removed++; continue; }
            kept.push_back(p);
        }
        current.swap(kept);
        std::cout << "    -> removed=" << removed << " remain=" << current.size() << std::endl;
    }
    return current;
}

// ================= 稀疏滤波 =================
static std::vector<PointXYZ> sparseFilter(const std::vector<PointXYZ> &pts) {
    if (pts.empty()) return pts;
    std::unordered_map<VoxKey, int, VoxKeyHash> density;
    density.reserve(pts.size());
    float inv = 1.0f / SPARSE_VOXEL_SIZE;
    for (auto &p : pts) density[{int(p.x*inv), int(p.y*inv), int(p.z*inv)}]++;

    std::vector<PointXYZ> out; out.reserve(pts.size());
    int removed = 0;
    for (auto &p : pts) {
        VoxKey k{int(p.x*inv), int(p.y*inv), int(p.z*inv)};
        int sum = 0;
        for (int dx = -1; dx <= 1 && sum < SPARSE_MIN_NEIGHBORS; ++dx)
            for (int dy = -1; dy <= 1 && sum < SPARSE_MIN_NEIGHBORS; ++dy)
                for (int dz = -1; dz <= 1 && sum < SPARSE_MIN_NEIGHBORS; ++dz) {
                    auto it = density.find({k.x+dx, k.y+dy, k.z+dz});
                    if (it != density.end()) sum += it->second;
                }
        if (sum >= SPARSE_MIN_NEIGHBORS) out.push_back(p); else removed++;
    }
    std::cout << "    [Sparse] removed=" << removed << " remain=" << out.size() << std::endl;
    return out;
}

// ================= Edge Flap (PCL KD-tree, 对齐 640) =================
static std::vector<PointXYZ> edgeFlap(const std::vector<PointXYZ> &pts) {
    if ((int)pts.size() < EDGEFLAP_K) return pts;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    cloud->resize(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        cloud->points[i].x = pts[i].x; cloud->points[i].y = pts[i].y; cloud->points[i].z = pts[i].z;
    }
    pcl::search::KdTree<pcl::PointXYZ> tree;
    tree.setInputCloud(cloud);
    std::vector<int> indices(EDGEFLAP_K);
    std::vector<float> distances(EDGEFLAP_K);
    std::vector<float> asymmetry(pts.size(), -1.0f);
    float maxAsym = 0;

    for (size_t i = 0; i < pts.size(); ++i) {
        if (!std::isfinite(pts[i].x)) continue;
        int found = tree.nearestKSearch((int)i, EDGEFLAP_K, indices, distances);
        if (found < EDGEFLAP_K/2) continue;
        double cx = 0, cy = 0, cz = 0;
        for (int j = 0; j < found; ++j) {
            cx += cloud->points[indices[j]].x - pts[i].x;
            cy += cloud->points[indices[j]].y - pts[i].y;
            cz += cloud->points[indices[j]].z - pts[i].z;
        }
        cx /= found; cy /= found; cz /= found;
        double cDist = std::sqrt(cx*cx + cy*cy + cz*cz);
        double avgD = 0;
        for (int j = 0; j < found; ++j) avgD += std::sqrt(distances[j]);
        avgD /= found;
        if (avgD < 1e-9) continue;
        asymmetry[i] = (float)(cDist / avgD);
        maxAsym = std::max(maxAsym, asymmetry[i]);
    }

    std::vector<PointXYZ> out; out.reserve(pts.size());
    int rm = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (asymmetry[i] < 0 || asymmetry[i] <= EDGEFLAP_THRESH) out.push_back(pts[i]);
        else rm++;
    }
    std::cout << "    [EdgeFlap] k=" << EDGEFLAP_K << " thresh=" << EDGEFLAP_THRESH
              << " maxAsym=" << maxAsym << " removed=" << rm << " kept=" << out.size() << std::endl;
    return out;
}

// ================= 欧氏聚类 (合并后) =================
static std::vector<PointXYZ> extractLargestCluster(const std::vector<PointXYZ> &pts) {
    if (pts.empty()) return pts;
    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> grid;
    grid.reserve(pts.size() * 2);
    float inv = 1.0f / CLUSTER_TOLERANCE;
    for (int i = 0; i < (int)pts.size(); ++i)
        grid[{int(pts[i].x*inv), int(pts[i].y*inv), int(pts[i].z*inv)}].push_back(i);

    std::vector<int> cid(pts.size(), -1);
    std::vector<int> csz;

    for (auto &kv : grid) {
        if (cid[kv.second[0]] != -1) continue;
        int id = (int)csz.size(), sz = 0;
        std::queue<VoxKey> q;
        q.push(kv.first);
        for (int idx : kv.second) cid[idx] = id;
        sz += (int)kv.second.size();
        while (!q.empty()) {
            VoxKey c = q.front(); q.pop();
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        if (!dx && !dy && !dz) continue;
                        auto it = grid.find({c.x+dx, c.y+dy, c.z+dz});
                        if (it == grid.end() || cid[it->second[0]] == id) continue;
                        for (int idx : it->second) cid[idx] = id;
                        sz += (int)it->second.size();
                        q.push(it->first);
                    }
        }
        csz.push_back(sz);
    }

    int bestId = -1, bestSize = 0;
    for (int i = 0; i < (int)csz.size(); ++i)
        if (csz[i] > bestSize) { bestSize = csz[i]; bestId = i; }

    std::vector<int> sorted = csz;
    std::sort(sorted.begin(), sorted.end(), std::greater<int>());
    std::cout << "    [Cluster] " << csz.size() << " clusters, largest=" << bestSize
              << "  Top5: ";
    for (int i = 0; i < std::min((int)sorted.size(), 5); ++i)
        std::cout << sorted[i] << " ";
    std::cout << std::endl;

    if (bestId < 0) return {};
    if (bestSize < CLUSTER_MIN_SIZE)
        std::cout << "    [Cluster] WARNING: largest " << bestSize << " < min " << CLUSTER_MIN_SIZE << std::endl;

    std::vector<PointXYZ> out; out.reserve(bestSize);
    for (int i = 0; i < (int)pts.size(); ++i)
        if (cid[i] == bestId) out.push_back(pts[i]);
    return out;
}

// ================= SOR =================
static std::vector<PointXYZ> sorFilter(const std::vector<PointXYZ> &pts) {
    if (pts.size() < (size_t)(SOR_K + 1)) return pts;
    std::unordered_map<VoxKey, std::vector<int>, VoxKeyHash> grid;
    grid.reserve(pts.size() * 2);
    float inv = 1.0f / SOR_SEARCH_RADIUS;
    for (int i = 0; i < (int)pts.size(); ++i)
        grid[{int(pts[i].x*inv), int(pts[i].y*inv), int(pts[i].z*inv)}].push_back(i);

    std::vector<float> meanDist(pts.size(), 1e30f);
    std::vector<float> dists; dists.reserve(128);

    for (int i = 0; i < (int)pts.size(); ++i) {
        VoxKey sv{int(pts[i].x*inv), int(pts[i].y*inv), int(pts[i].z*inv)};
        dists.clear();
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = grid.find({sv.x+dx, sv.y+dy, sv.z+dz});
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        if (j == i) continue;
                        float ddx = pts[j].x - pts[i].x;
                        float ddy = pts[j].y - pts[i].y;
                        float ddz = pts[j].z - pts[i].z;
                        dists.push_back(std::sqrt(ddx*ddx + ddy*ddy + ddz*ddz));
                    }
                }
        if ((int)dists.size() < SOR_K) continue;
        std::nth_element(dists.begin(), dists.begin() + SOR_K, dists.end());
        float sum = 0;
        for (int m = 0; m < SOR_K; ++m) sum += dists[m];
        meanDist[i] = sum / SOR_K;
    }

    double mu = 0, sig = 0; int cnt = 0;
    for (float d : meanDist) {
        if (d < 1e29f) { mu += d; cnt++; }
    }
    if (!cnt) return pts;
    mu /= cnt;
    for (float d : meanDist)
        if (d < 1e29f) sig += (d - mu) * (d - mu);
    sig = std::sqrt(sig / cnt);
    double th = mu + SOR_ALPHA * sig;

    std::vector<PointXYZ> out; out.reserve(pts.size());
    int rm = 0;
    for (int i = 0; i < (int)pts.size(); ++i) {
        if (meanDist[i] <= th) out.push_back(pts[i]); else rm++;
    }
    std::cout << "    [SOR] mu=" << mu << " sig=" << sig << " th=" << th
              << " removed=" << rm << " kept=" << out.size() << std::endl;
    return out;
}

// ================= 点云 PCD 保存 =================
static void savePCD(const std::string &path, const std::vector<PointXYZ> &pts) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return;
    out << "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        << "WIDTH " << pts.size() << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        << "POINTS " << pts.size() << "\nDATA binary\n";
    if (!pts.empty())
        out.write((const char*)pts.data(), pts.size() * sizeof(PointXYZ));
}

// OpenCV Hershey 字体不能正确显示中文；这里用 Windows GDI 在 Mat 上绘制 UTF-8 中文。
static std::wstring utf8ToWide(const std::string &s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return L"";
    std::wstring w((size_t)n - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}

static void drawTextCN(cv::Mat &img, const std::string &text, cv::Point org,
                       int fontSize, cv::Scalar bgr, int weight = FW_NORMAL) {
    if (img.empty() || img.type() != CV_8UC3) return;
    std::wstring wtext = utf8ToWide(text);
    if (wtext.empty()) return;

    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = img.cols;
    bmi.bmiHeader.biHeight = -img.rows;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void *bits = nullptr;
    HDC screen = GetDC(nullptr);
    HDC hdc = CreateCompatibleDC(screen);
    HBITMAP hbmp = CreateDIBSection(screen, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
    ReleaseDC(nullptr, screen);
    if (!hdc || !hbmp || !bits) {
        if (hbmp) DeleteObject(hbmp);
        if (hdc) DeleteDC(hdc);
        return;
    }

    HGDIOBJ oldBmp = SelectObject(hdc, hbmp);
    unsigned char *dst = static_cast<unsigned char *>(bits);
    for (int y = 0; y < img.rows; ++y) {
        const cv::Vec3b *src = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < img.cols; ++x) {
            size_t k = ((size_t)y * img.cols + x) * 4;
            dst[k + 0] = src[x][0];
            dst[k + 1] = src[x][1];
            dst[k + 2] = src[x][2];
            dst[k + 3] = 255;
        }
    }

    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB((int)bgr[2], (int)bgr[1], (int)bgr[0]));
    HFONT font = CreateFontW(-fontSize, 0, 0, 0, weight, FALSE, FALSE, FALSE,
                             DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                             CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Microsoft YaHei");
    HGDIOBJ oldFont = SelectObject(hdc, font);
    TextOutW(hdc, org.x, org.y, wtext.c_str(), (int)wtext.size());
    GdiFlush();

    for (int y = 0; y < img.rows; ++y) {
        cv::Vec3b *out = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < img.cols; ++x) {
            size_t k = ((size_t)y * img.cols + x) * 4;
            out[x] = cv::Vec3b(dst[k + 0], dst[k + 1], dst[k + 2]);
        }
    }

    SelectObject(hdc, oldFont);
    SelectObject(hdc, oldBmp);
    DeleteObject(font);
    DeleteObject(hbmp);
    DeleteDC(hdc);
}

// ================= 预览渲染 (对齐 640) =================
static cv::Mat renderPreview(const std::vector<PointXYZ> &pts, int W, int H, const std::string &title) {
    cv::Mat img = cv::Mat::zeros(H, W, CV_8UC3);
    if (pts.empty()) {
        drawTextCN(img, "点云为空", cv::Point(W/2-80, H/2), 36, cv::Scalar(0,255,255), FW_BOLD);
        return img;
    }
    double cx = 0, cy = 0, cz = 0;
    for (auto &p : pts) { cx += p.x; cy += p.y; cz += p.z; }
    cx /= pts.size(); cy /= pts.size(); cz /= pts.size();

    const float az = 35.0f * 3.14159265f / 180.0f;
    const float el = 25.0f * 3.14159265f / 180.0f;
    const float cosA = std::cos(az), sinA = std::sin(az);
    const float cosE = std::cos(el), sinE = std::sin(el);

    float umin = 1e30f, umax = -1e30f, vmin = 1e30f, vmax = -1e30f;
    float zmin = 1e30f, zmax = -1e30f;
    for (auto &p : pts) {
        float dx = p.x - (float)cx, dy = p.y - (float)cy, dz = p.z - (float)cz;
        float ux = dx*cosA - dy*sinA, uy = dx*sinA + dy*cosA;
        float v  = -(uy*cosE - dz*sinE);
        umin = std::min(umin, ux); umax = std::max(umax, ux);
        vmin = std::min(vmin, v);  vmax = std::max(vmax, v);
        zmin = std::min(zmin, p.z); zmax = std::max(zmax, p.z);
    }
    if (umax - umin < 1e-6f || vmax - vmin < 1e-6f) return img;

    const int PAD = 60;
    float scale = std::min((W-2*PAD)/(umax-umin), (H-2*PAD)/(vmax-vmin));
    float offU  = W/2.0f - (umin+umax)/2*scale;
    float offV  = H/2.0f - (vmin+vmax)/2*scale;
    float invZr = (zmax > zmin) ? 1.0f/(zmax - zmin) : 1.0f;

    for (auto &p : pts) {
        float dx = p.x - (float)cx, dy = p.y - (float)cy, dz = p.z - (float)cz;
        float ux = dx*cosA - dy*sinA, uy = dx*sinA + dy*cosA;
        float v  = -(uy*cosE - dz*sinE);
        int ui = (int)(ux*scale + offU), vi = (int)(v*scale + offV);
        if ((unsigned)ui >= (unsigned)W || (unsigned)vi >= (unsigned)H) continue;
        float t = (p.z - zmin) * invZr;
        int B = (int)(200*(1-t)), G = (int)(80+170*t), R = (int)(50+200*t);
        img.at<cv::Vec3b>(vi, ui) = cv::Vec3b((uchar)B, (uchar)G, (uchar)R);
    }
    drawTextCN(img, "点数=" + std::to_string(pts.size()), cv::Point(20, 20), 26, cv::Scalar(0,255,0), FW_BOLD);
    if (!title.empty())
        drawTextCN(img, title, cv::Point(20, H-38), 24, cv::Scalar(255,255,255), FW_BOLD);
    drawTextCN(img, "空格：单帧采集    B：连拍30帧    →：下一头    ESC：退出",
               cv::Point(20, H-75), 23, cv::Scalar(0,220,220), FW_BOLD);
    return img;
}

// ================= main =================
int main() {
    _putenv("OPENCV_VIDEOIO_PRIORITY_MSMF=0");
    _putenv("OPENCV_VIDEOIO_PRIORITY_DSHOW=0");
    SetConsoleCtrlHandler(ConsoleHandler, TRUE);
    srand((unsigned)time(0));

    loadCrop(PICKING_FILE);
    loadTransforms(TRANSFORM_FILE);
    ensureDir(SAVE_DIR_ROOT);

    std::cout << "[Sync] K4A Wrapper wired sync mode enabled. Native SDK sync rewrite is disabled." << std::endl;

    // ---- K4A 设备初始化 ----
    uint32_t dc = k4a_device_get_installed_count();
    std::cout << "[K4A] " << dc << " devices" << std::endl;
    if (dc < 3) { std::cerr << "Need 3 devices!" << std::endl; return -1; }

    k4a_device_t devs[3] = {nullptr};
    std::string sns[3];
    k4a_device_configuration_t cfgs[3];
    k4a_transformation_t trans[3] = {nullptr};
    k4a_calibration_t cals[3];
    int iTop = -1, iLeft = -1, iRight = -1;

    for (uint32_t i = 0; i < dc; i++) {
        k4a_device_open(i, &devs[i]);
        size_t sz = 0; k4a_device_get_serialnum(devs[i], nullptr, &sz);
        std::vector<char> buf(sz); k4a_device_get_serialnum(devs[i], buf.data(), &sz);
        sns[i] = buf.data();
        std::cout << "  [" << i << "] " << sns[i] << std::endl;
        if (sns[i] == SN_MASTER)  iTop   = i;
        if (sns[i] == SN_SLAVE_2) iLeft  = i;
        if (sns[i] == SN_SLAVE_1) iRight = i;
    }
    if (iTop < 0 || iLeft < 0 || iRight < 0) {
        std::cerr << "SN mismatch!" << std::endl; return -1;
    }

    std::string snMap[3];
    snMap[iTop] = SN_MASTER; snMap[iLeft] = SN_SLAVE_2; snMap[iRight] = SN_SLAVE_1;

    std::cout << "[Resolution] depth/IR=640x576 (K4A_DEPTH_MODE_NFOV_UNBINNED), "
              << "color=1280x720 MJPG, fps=30" << std::endl;

    for (int i = 0; i < 3; i++) {
        cfgs[i] = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
        cfgs[i].color_format = K4A_IMAGE_FORMAT_COLOR_MJPG;
        cfgs[i].color_resolution = K4A_COLOR_RESOLUTION_720P;
        cfgs[i].depth_mode = K4A_DEPTH_MODE_NFOV_UNBINNED;
        cfgs[i].camera_fps = K4A_FRAMES_PER_SECOND_30;
        cfgs[i].synchronized_images_only = false; // 诊断时保留 partial capture，区分 depth/color/USB 哪一路失败
        cfgs[i].depth_delay_off_color_usec = 0;
        cfgs[i].wired_sync_mode = (i == iTop) ? K4A_WIRED_SYNC_MODE_MASTER : K4A_WIRED_SYNC_MODE_SUBORDINATE;
        cfgs[i].subordinate_delay_off_master_usec = 0;
        std::cout << "  [SyncConfig] " << sns[i] << " requested="
                  << syncModeName(cfgs[i].wired_sync_mode) << std::endl;
    }

    for (int i = 0; i < 3; i++) {
        if (i == iTop) continue;
        std::cout << "Starting SUB: " << sns[i] << std::endl;
        if(k4a_device_start_cameras(devs[i], &cfgs[i]) != K4A_RESULT_SUCCEEDED) {
            std::cerr << "Failed to start subordinate camera: " << sns[i] << std::endl;
            return -1;
        }
        std::cout << "  [SyncMode] requested=" << syncModeName(cfgs[i].wired_sync_mode) << std::endl;
        if(k4a_device_get_calibration(devs[i], cfgs[i].depth_mode, cfgs[i].color_resolution, &cals[i]) != K4A_RESULT_SUCCEEDED) {
            std::cerr << "Failed to get calibration: " << sns[i] << std::endl;
            return -1;
        }
        trans[i] = k4a_transformation_create(&cals[i]);
    }
    std::cout << "[Sync] Waiting 5s for subordinate streams to stabilize..." << std::endl;
    Sleep(5000);
    std::cout << "Starting MASTER: " << sns[iTop] << std::endl;
    if(k4a_device_start_cameras(devs[iTop], &cfgs[iTop]) != K4A_RESULT_SUCCEEDED) {
        std::cerr << "Failed to start master camera: " << sns[iTop] << std::endl;
        return -1;
    }
    std::cout << "  [SyncMode] requested=" << syncModeName(cfgs[iTop].wired_sync_mode) << std::endl;
    if(k4a_device_get_calibration(devs[iTop], cfgs[iTop].depth_mode, cfgs[iTop].color_resolution, &cals[iTop]) != K4A_RESULT_SUCCEEDED) {
        std::cerr << "Failed to get calibration: " << sns[iTop] << std::endl;
        return -1;
    }
    trans[iTop] = k4a_transformation_create(&cals[iTop]);
    Sleep(1000);

    std::cout << "[HealthCheck] Checking first captures after stream start..." << std::endl;
    for(int i = 0; i < 3; ++i) {
        k4a_capture_t cap = nullptr;
        k4a_wait_result_t wr = k4a_device_get_capture(devs[i], &cap, 3000);
        bool hasDepth = false;
        bool hasColor = false;
        if(wr == K4A_WAIT_RESULT_SUCCEEDED && cap) {
            k4a_image_t depth = k4a_capture_get_depth_image(cap);
            k4a_image_t color = k4a_capture_get_color_image(cap);
            hasDepth = depth != nullptr;
            hasColor = color != nullptr;
            if(depth) k4a_image_release(depth);
            if(color) k4a_image_release(color);
            k4a_capture_release(cap);
        }
        std::cout << "  [HealthCheck] " << sns[i]
                  << " wait=" << waitResultName(wr)
                  << " depth=" << (hasDepth ? "YES" : "NO")
                  << " color=" << (hasColor ? "YES" : "NO") << std::endl;
    }

    // ---- GUI 初始化 ----
    const int PW = 1280, PH = 720;
    // OpenCV window titles on Windows do not reliably accept UTF-8 Chinese.
    // Keep the title ASCII; all in-window operation text is drawn in Chinese.
    const std::string WINDOW_NAME = "Orbbec Multi-Camera Capture";
    cv::namedWindow(WINDOW_NAME, cv::WINDOW_NORMAL);
    cv::resizeWindow(WINDOW_NAME, PW, PH);
    {
        cv::Mat splash = cv::Mat::zeros(PH, PW, CV_8UC3);
        drawTextCN(splash, "正在初始化相机，请稍候...", cv::Point(80, PH/2), 38, cv::Scalar(0,255,0), FW_BOLD);
        cv::imshow(WINDOW_NAME, splash);
        cv::waitKey(1);
    }

    // ---- 第一头猪 ----
    int pigIdx = 1;
    uint64_t frameCount = 0;
    std::string pigDir;
    cv::Mat latestPreview;

    auto startNewPig = [&]() {
        char ib[8]; std::snprintf(ib, sizeof(ib), "%03d", pigIdx);
        pigDir = std::string(SAVE_DIR_ROOT) + "/" + currentTimestamp() + "_rgb720_pig" + ib;
        ensureDir(pigDir);
        ensureDir(pigDir + "/merged");
        for (int i = 0; i < 3; i++) {
            ensureDir(pigDir + "/" + snMap[i]);
            ensureDir(pigDir + "/" + snMap[i] + "/color");
            ensureDir(pigDir + "/" + snMap[i] + "/depth");
            ensureDir(pigDir + "/" + snMap[i] + "/pointcloud");
            ensureDir(pigDir + "/" + snMap[i] + "/pointcloud_registered");
            if(!saveK4ACalibration(pigDir, snMap[i], cals[i], cfgs[i].depth_mode, cfgs[i].color_resolution)) {
                std::cerr << "  [Calibration] failed to save " << snMap[i] << std::endl;
            }
        }
        frameCount = 0;
        latestPreview.release();
        std::cout << "\n[NewPig] pig #" << pigIdx << "  dir=" << pigDir << std::endl;
    };
    startNewPig();

    auto makeSplash = [&](const std::string &hint) {
        cv::Mat img = cv::Mat::zeros(PH, PW, CV_8UC3);
        drawTextCN(img, "第 " + std::to_string(pigIdx) + " 头猪    已采集 " + std::to_string(frameCount) + " 次",
                   cv::Point(40, 45), 34, cv::Scalar(0, 255, 0), FW_BOLD);
        drawTextCN(img, hint, cv::Point(40, PH/2), 30, cv::Scalar(255, 255, 255), FW_BOLD);
        drawTextCN(img, "空格：单帧采集    B：连拍30帧    →：下一头    ESC：退出",
                   cv::Point(40, PH - 70), 26, cv::Scalar(0, 220, 220), FW_BOLD);
        return img;
    };

    auto makeBurstMenu = [&](bool burstOk, const std::string &status) {
        cv::Mat img = cv::Mat::zeros(PH, PW, CV_8UC3);
        cv::Scalar statusColor = burstOk ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 180, 255);
        drawTextCN(img, burstOk ? "连拍采集完成" : "连拍采集异常", cv::Point(40, 60), 40, statusColor, FW_BOLD);
        drawTextCN(img, "保存目录：" + pigDir, cv::Point(40, 135), 22, cv::Scalar(220, 220, 220), FW_NORMAL);
        drawTextCN(img, status, cv::Point(40, 195), 28, statusColor, FW_BOLD);
        drawTextCN(img, "P：将当前文件夹离线转换为点云", cv::Point(40, 320), 28, cv::Scalar(0, 220, 220), FW_BOLD);
        drawTextCN(img, "N / →：下一头猪，新建文件夹", cv::Point(40, 380), 28, cv::Scalar(0, 220, 220), FW_BOLD);
        drawTextCN(img, "B：继续在当前文件夹连拍", cv::Point(40, 440), 28, cv::Scalar(0, 220, 220), FW_BOLD);
        drawTextCN(img, "ESC：退出程序", cv::Point(40, 500), 28, cv::Scalar(0, 220, 220), FW_BOLD);
        return img;
    };

    auto runBurstSyncTest = [&]() -> bool {
        std::string burstTag = currentTimestamp();
        std::string burstPath = pigDir + "/merged/" + burstTag + "_burst30_sync_test.csv";
        std::ofstream out(burstPath);
        out << "frame,status,drift_us,"
            << snMap[0] << "_device_ts_us," << snMap[1] << "_device_ts_us," << snMap[2] << "_device_ts_us,"
            << snMap[0] << "_system_ts_ns," << snMap[1] << "_system_ts_ns," << snMap[2] << "_system_ts_ns,"
            << snMap[0] << "_depth," << snMap[0] << "_color,"
            << snMap[1] << "_depth," << snMap[1] << "_color,"
            << snMap[2] << "_depth," << snMap[2] << "_color\n";

        std::cout << "\n[BurstSync] Start " << BURST_SYNC_TEST_FRAMES
                  << " synchronized-frame capture. Save RGB/depth only. CSV=" << burstPath << std::endl;
        for (int i = 0; i < 3; i++) flushCaptureQueue(devs[i], sns[i]);
        Sleep(100);

        int okCount = 0;
        int failCount = 0;
        int64_t minDrift = INT64_MAX, maxDrift = 0, sumDrift = 0;

        for (int f = 0; f < BURST_SYNC_TEST_FRAMES; ++f) {
            k4a_capture_t caps[3] = {nullptr};
            uint64_t timestamps[3] = {0};
            uint64_t systemTimestampsNs[3] = {0};
            int64_t driftUs = 0;
            bool ok = getStrictSyncedCaptureSet(devs, sns, caps, timestamps, systemTimestampsNs, driftUs);

            out << f << "," << (ok ? "OK" : "FAIL") << ",";
            if (ok) {
                bool savedDepth[3] = {false, false, false};
                bool savedColor[3] = {false, false, false};
                ++okCount;
                minDrift = std::min(minDrift, driftUs);
                maxDrift = std::max(maxDrift, driftUs);
                sumDrift += driftUs;
                out << driftUs << ",";
                std::cout << "  [BurstSync] frame " << std::setw(2) << f
                          << " OK drift=" << driftUs << "us" << std::endl;

                std::string frameName = "burst_" + burstTag + "_" + formatIndex(f);
                for (int cam = 0; cam < 3; ++cam) {
                    const std::string &sn = snMap[cam];

                    k4a_image_t col = k4a_capture_get_color_image(caps[cam]);
                    if (col) {
                        std::string jpgPath = pigDir + "/" + sn + "/color/" + frameName + ".jpg";
                        std::ofstream outJpg(jpgPath, std::ios::binary);
                        if (outJpg) {
                            outJpg.write((const char*)k4a_image_get_buffer(col), k4a_image_get_size(col));
                            savedColor[cam] = true;
                        }
                        k4a_image_release(col);
                    }

                    k4a_image_t depth = k4a_capture_get_depth_image(caps[cam]);
                    if (depth) {
                        int w = k4a_image_get_width_pixels(depth);
                        int h = k4a_image_get_height_pixels(depth);
                        cv::Mat dm(h, w, CV_16UC1, (void*)k4a_image_get_buffer(depth));
                        savedDepth[cam] = cv::imwrite(pigDir + "/" + sn + "/depth/" + frameName + ".png", dm);
                        k4a_image_release(depth);
                    }
                }
                out << timestamps[0] << "," << timestamps[1] << "," << timestamps[2] << ","
                    << systemTimestampsNs[0] << "," << systemTimestampsNs[1] << "," << systemTimestampsNs[2] << ","
                    << (savedDepth[0] ? 1 : 0) << "," << (savedColor[0] ? 1 : 0) << ","
                    << (savedDepth[1] ? 1 : 0) << "," << (savedColor[1] ? 1 : 0) << ","
                    << (savedDepth[2] ? 1 : 0) << "," << (savedColor[2] ? 1 : 0) << "\n";
                releaseCaptures(caps);
                cv::waitKey(1);
                continue;
            } else {
                ++failCount;
                out << ",";
                std::cout << "  [BurstSync] frame " << std::setw(2) << f
                          << " FAIL" << std::endl;

                int deadCam = -1;
                for (int cam = 0; cam < 3; ++cam) {
                    if (g_lastSyncWindowFrames[cam] == 0) {
                        deadCam = cam;
                        break;
                    }
                }
                if (deadCam >= 0) {
                    std::cout << "  [BurstSync] ABORT: " << snMap[deadCam]
                              << " returned 0 depth frames in the last sync window. "
                              << "This is a camera/USB/stream issue, not a timestamp-pairing issue."
                              << std::endl;
                    out << "abort,no_frames_from_" << snMap[deadCam] << ",,,,,,\n";
                    releaseCaptures(caps);
                    break;
                }
            }

            out << timestamps[0] << "," << timestamps[1] << "," << timestamps[2] << ","
                << systemTimestampsNs[0] << "," << systemTimestampsNs[1] << "," << systemTimestampsNs[2]
                << ",0,0,0,0,0,0\n";
            releaseCaptures(caps);
            cv::waitKey(1);
        }

        double avgDrift = okCount > 0 ? static_cast<double>(sumDrift) / okCount : 0.0;
        out << "summary,ok=" << okCount << " fail=" << failCount
            << ",avg=" << avgDrift << " min=" << (okCount > 0 ? minDrift : 0)
            << " max=" << maxDrift << ",,,,,\n";
        out.close();

        std::cout << "[BurstSync] Done. ok=" << okCount
                  << " fail=" << failCount
                  << " avg=" << std::fixed << std::setprecision(1) << avgDrift << "us"
                  << " min=" << (okCount > 0 ? minDrift : 0) << "us"
                  << " max=" << maxDrift << "us" << std::endl;

        latestPreview = makeSplash("连拍完成：成功 " + std::to_string(okCount) +
                                   " 帧，失败 " + std::to_string(failCount) + " 帧");
        cv::imshow(WINDOW_NAME, latestPreview);
        cv::waitKey(1);
        return okCount > 0;
    };

    auto runOfflineProcessForCurrentPig = [&]() {
        latestPreview = makeBurstMenu(true, "正在离线转换点云，请稍候...");
        cv::imshow(WINDOW_NAME, latestPreview);
        cv::waitKey(1);

        std::string exePath = exeDir() + "\\BurstK4AOfflineProcess.exe";
        std::string capturePath = toAbsoluteFromExeDir(pigDir);
        const char *args[] = { exePath.c_str(), capturePath.c_str(), nullptr };
        std::cout << "[Offline] " << exePath << " " << capturePath << std::endl;
        int rc = static_cast<int>(_spawnv(_P_WAIT, exePath.c_str(), args));
        std::string status = (rc == 0)
            ? "离线转换完成。"
            : "离线转换失败，请查看控制台输出。";
        latestPreview = makeBurstMenu(rc == 0, status);
        cv::imshow(WINDOW_NAME, latestPreview);
        cv::waitKey(1);
    };

    auto showBurstCompleteMenu = [&](bool burstOk) {
        std::string status = burstOk ? "30帧连拍已保存。" : "连拍存在失败帧，请查看CSV或控制台日志。";
        latestPreview = makeBurstMenu(burstOk, status);
        cv::imshow(WINDOW_NAME, latestPreview);

        while(g_running) {
            int k = cv::waitKeyEx(0);
            if(k == 27) {
                g_running = false;
                return;
            }
            if(k == 'p' || k == 'P') {
                runOfflineProcessForCurrentPig();
                continue;
            }
            if(k == 'n' || k == 'N' || k == 2555904 || k == 0x270000) {
                pigIdx++;
                startNewPig();
                return;
            }
            if(k == 'b' || k == 'B') {
                bool nextOk = runBurstSyncTest();
                status = nextOk ? "30帧连拍已保存。" : "连拍存在失败帧，请查看CSV或控制台日志。";
                latestPreview = makeBurstMenu(nextOk, status);
                cv::imshow(WINDOW_NAME, latestPreview);
                continue;
            }
        }
    };

    std::cout << "\n>>> Ready. [Space] capture   [B] burst sync test   [->] next pig   [ESC] exit" << std::endl;

    // ==================== 主循环 ====================
    // 不做 per-loop drain——Femto Bolt 深度引擎异步，timeout=0 取帧时
    // depth 可能还没附加到 capture，drain 会把半成品拿走导致后续 NO DEPTH。
    // 改为抓拍前集中 drain + retry 取全 depth（见 SPACE 处理）。
    while (g_running) {
        // 显示
        if (latestPreview.empty())
            cv::imshow(WINDOW_NAME, makeSplash("准备就绪：按空格采集当前猪只。"));
        else
            cv::imshow(WINDOW_NAME, latestPreview);

        int key = cv::waitKeyEx(30);
        if (key == 27) { g_running = false; break; }
        if (key == 2555904 || key == 0x270000) {
            pigIdx++;
            startNewPig();
            continue;
        }
        if (key == 'b' || key == 'B') {
            bool burstOk = runBurstSyncTest();
            showBurstCompleteMenu(burstOk);
            continue;
        }
        if (key != ' ') continue;

        // ============ SPACE: 抓拍 ============
        // Step A: Drain 所有相机，丢掉按下空格前积压的旧帧
        for (int i = 0; i < 3; i++) {
            flushCaptureQueue(devs[i], sns[i]);
        }
        Sleep(100);

        // Step B: 严格同步取帧。三台 depth 设备时间戳 drift 超过阈值则不保存。
        k4a_capture_t caps[3] = {nullptr};
        uint64_t timestamps[3] = {0};
        uint64_t systemTimestampsNs[3] = {0};
        int64_t syncDriftUs = 0;
        bool allOk = getStrictSyncedCaptureSet(devs, sns, caps, timestamps, systemTimestampsNs, syncDriftUs);
        if (!allOk) {
            std::cerr << "Strict synchronized capture failed. No files were saved for this trigger." << std::endl;
            releaseCaptures(caps);
            continue;
        }

        std::string idxStr = formatIndex(frameCount++);
        std::cout << "\n======== Pig #" << pigIdx << " capture " << idxStr << " ========" << std::endl;

        const std::string pigMerged = pigDir + "/merged";

        {
            std::ofstream syncLog(pigMerged + "/" + idxStr + "_k4a_sync_timestamps.csv");
            syncLog << "device,sync_role,depth_device_timestamp_us,depth_system_timestamp_ns\n";
            for(int i = 0; i < 3; ++i) {
                syncLog << snMap[i] << "," << syncModeName(cfgs[i].wired_sync_mode) << ","
                        << timestamps[i] << "," << systemTimestampsNs[i] << "\n";
            }
            syncLog << "drift_us,summary," << syncDriftUs << ",\n";
        }

        // Step D: Save + process per camera（Burst 版本: 再次 get depth/color）
        std::vector<PointXYZ> pigPerCam[3];
        for (int i = 0; i < 3; i++) {
            std::string sn = snMap[i];
            std::cout << "  [TS] " << sn << " depth_device_ts=" << timestamps[i]
                      << "us system_ts=" << systemTimestampsNs[i] << "ns" << std::endl;

            k4a_image_t col = k4a_capture_get_color_image(caps[i]);
            if (col) {
                std::string jpgPath = pigDir + "/" + sn + "/color/" + idxStr + ".jpg";
                std::ofstream outJpg(jpgPath, std::ios::binary);
                if (outJpg) outJpg.write((const char*)k4a_image_get_buffer(col), k4a_image_get_size(col));
                k4a_image_release(col);
            }

            k4a_image_t depth = k4a_capture_get_depth_image(caps[i]);
            if (!depth) {
                std::cerr << "  " << sn << " NO DEPTH!" << std::endl;
                continue;
            }
            int w = k4a_image_get_width_pixels(depth), h = k4a_image_get_height_pixels(depth);
            cv::Mat dm(h, w, CV_16UC1, (void*)k4a_image_get_buffer(depth));
            cv::imwrite(pigDir + "/" + sn + "/depth/" + idxStr + ".png", dm);

            auto local = k4aToPoints(depth, trans[i]);
            savePCD(pigDir + "/" + sn + "/pointcloud/" + idxStr + ".pcd", local);

            cv::Matx44f T = getWorldTransform(sn);
            auto reg = xformCloud(local, T);
            // Compute world-space centroid for alignment diagnostic
            double scx = 0, scy = 0, scz = 0;
            for(auto &p : reg) { scx += p.x; scy += p.y; scz += p.z; }
            if(!reg.empty()) { scx /= reg.size(); scy /= reg.size(); scz /= reg.size(); }
            std::cout << "  [Reg] " << sn << " local=" << local.size() << " reg=" << reg.size()
                      << "  centroid_world=(" << std::fixed << std::setprecision(3) << scx << "," << scy << "," << scz << ")" << std::endl;
            savePCD(pigDir + "/" + sn + "/pointcloud_registered/" + idxStr + ".pcd", reg);

            auto crop = cropAABB(reg);
            auto noGnd = removeGround(crop);
            auto dense = sparseFilter(noGnd);
            pigPerCam[i] = edgeFlap(dense);
            savePCD(pigDir + "/" + sn + "/pointcloud_registered/" + idxStr + "_nogrd.pcd", pigPerCam[i]);

            std::cout << "  " << sn << " local=" << local.size() << " reg=" << reg.size()
                      << " crop=" << crop.size() << " clean=" << pigPerCam[i].size()
                      << " T=(" << T(0,3) << "," << T(1,3) << "," << T(2,3) << ")" << std::endl;

            k4a_image_release(depth);
        }

        // Step E: Merge + Cluster + SOR
        std::vector<PointXYZ> merged;
        size_t total = 0;
        for (int i = 0; i < 3; i++) total += pigPerCam[i].size();
        merged.reserve(total);
        for (int i = 0; i < 3; i++)
            merged.insert(merged.end(), pigPerCam[i].begin(), pigPerCam[i].end());
        savePCD(pigMerged + "/" + idxStr + "_merged.pcd", merged);
        saveTransformsSnapshot(pigMerged + "/" + idxStr + "_transforms.txt");

        std::vector<PointXYZ> pig = extractLargestCluster(merged);
        savePCD(pigMerged + "/" + idxStr + "_merged_pig.pcd", pig);

        std::vector<PointXYZ> pigSor = sorFilter(pig);
        savePCD(pigMerged + "/" + idxStr + "_merged_pig_sor.pcd", pigSor);

        std::cout << "  merged=" << merged.size() << " pig=" << pig.size()
                  << " sor=" << pigSor.size() << std::endl;

        std::string title = "第 " + std::to_string(pigIdx) + " 头猪    第 " + idxStr + " 次采集    SOR滤波结果";
        latestPreview = renderPreview(pigSor, PW, PH, title);
        cv::imwrite(pigMerged + "/" + idxStr + "_merged_pig_sor_preview.png", latestPreview);
        cv::imshow(WINDOW_NAME, latestPreview);
        cv::waitKey(1);

        for (int i = 0; i < 3; i++) k4a_capture_release(caps[i]);
    }

    // 清理
    for (int i = 0; i < 3; i++) {
        if (trans[i]) k4a_transformation_destroy(trans[i]);
        k4a_device_stop_cameras(devs[i]);
        k4a_device_close(devs[i]);
    }
    cv::destroyAllWindows();
    std::cout << "\n[Done]" << std::endl;
    return 0;
}
