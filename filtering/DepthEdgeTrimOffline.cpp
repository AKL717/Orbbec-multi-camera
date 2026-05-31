#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <direct.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct PointXYZ {
    float x;
    float y;
    float z;
};

struct Roi {
    float xMin = -0.665141880512f;
    float xMax =  0.832401752472f;
    float yMin = -0.742685914040f;
    float yMax =  0.863867998123f;
    float zMin = -0.050000000000f;
    float zMax =  0.864604592323f;
};

struct TrimParams {
    std::string name;
    int depthJumpMm = 60;
    float minWorldZ = 0.08f;
    int roiNeighbor5x5Min = 12;
    int erodePixels = 1;
    bool removeWeakBoundaryWithoutJump = false;
};

struct CameraFiles {
    std::string sn;
    std::string depthPath;
    std::string localPath;
    std::string registeredPath;
};

struct CameraResult {
    std::vector<PointXYZ> roiRaw;
    std::vector<PointXYZ> kept;
    std::vector<PointXYZ> removed;
    size_t validDepthPixels = 0;
    size_t mappedPoints = 0;
};

std::string joinPath(const std::string &a, const std::string &b) {
    if(a.empty()) return b;
    char last = a[a.size() - 1];
    if(last == '\\' || last == '/') return a + b;
    return a + "\\" + b;
}

void ensureDir(const std::string &path) {
    _mkdir(path.c_str());
}

std::string trim(const std::string &value) {
    size_t start = 0;
    while(start < value.size() && std::isspace(static_cast<unsigned char>(value[start])) != 0) ++start;
    size_t end = value.size();
    while(end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) --end;
    return value.substr(start, end - start);
}

bool insideRoi(const PointXYZ &p, const Roi &roi) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)
        && p.x >= roi.xMin && p.x <= roi.xMax
        && p.y >= roi.yMin && p.y <= roi.yMax
        && p.z >= roi.zMin && p.z <= roi.zMax;
}

bool loadPCD(const std::string &path, std::vector<PointXYZ> &points, std::string &error) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if(!in.is_open()) {
        error = "failed to open PCD: " + path;
        return false;
    }

    std::string line;
    size_t pointCount = 0;
    bool isBinary = false;
    while(std::getline(in, line)) {
        std::string text = trim(line);
        if(text.rfind("POINTS", 0) == 0) {
            std::istringstream iss(text.substr(6));
            iss >> pointCount;
        }
        else if(text.rfind("DATA", 0) == 0) {
            isBinary = (trim(text.substr(4)) == "binary");
            break;
        }
    }

    if(!isBinary) {
        error = "only binary XYZ PCD is supported: " + path;
        return false;
    }
    if(pointCount == 0) {
        error = "PCD has no POINTS entry: " + path;
        return false;
    }

    points.resize(pointCount);
    in.read(reinterpret_cast<char *>(&points[0]), static_cast<std::streamsize>(pointCount * sizeof(PointXYZ)));
    if(!in) {
        error = "failed to read binary PCD payload: " + path;
        return false;
    }
    return true;
}

bool savePCD(const std::string &path, const std::vector<PointXYZ> &points, std::string &error) {
    std::ofstream out(path.c_str(), std::ios::binary);
    if(!out.is_open()) {
        error = "failed to create PCD: " + path;
        return false;
    }
    std::string header =
        "# .PCD v0.7\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH " + std::to_string(points.size()) + "\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        "POINTS " + std::to_string(points.size()) + "\n"
        "DATA binary\n";
    out.write(header.c_str(), static_cast<std::streamsize>(header.size()));
    if(!points.empty()) {
        out.write(reinterpret_cast<const char *>(&points[0]), static_cast<std::streamsize>(points.size() * sizeof(PointXYZ)));
    }
    if(!out) {
        error = "failed to write PCD: " + path;
        return false;
    }
    return true;
}

void appendPoints(std::vector<PointXYZ> &dst, const std::vector<PointXYZ> &src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

float percentile(std::vector<float> values, float q) {
    if(values.empty()) return 0.0f;
    std::sort(values.begin(), values.end());
    float pos = std::max(0.0f, std::min(1.0f, q)) * static_cast<float>(values.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    if(lo == hi) return values[lo];
    float t = pos - static_cast<float>(lo);
    return values[lo] * (1.0f - t) + values[hi] * t;
}

CameraResult trimOneCameraByLocalRangeGrid(const CameraFiles &files,
                                           const Roi &roi,
                                           const TrimParams &params,
                                           int gridW,
                                           int gridH) {
    CameraResult result;

    std::vector<PointXYZ> local;
    std::vector<PointXYZ> registered;
    std::string error;
    if(!loadPCD(files.localPath, local, error)) {
        std::cerr << "[Error] " << error << std::endl;
        return result;
    }
    if(!loadPCD(files.registeredPath, registered, error)) {
        std::cerr << "[Error] " << error << std::endl;
        return result;
    }
    if(local.size() != registered.size()) {
        std::cerr << "[Error] " << files.sn << " local PCD points=" << local.size()
                  << " registered PCD points=" << registered.size()
                  << ", cannot pair local/register points safely." << std::endl;
        return result;
    }

    std::vector<float> us;
    std::vector<float> vs;
    us.reserve(local.size());
    vs.reserve(local.size());
    for(const auto &p : local) {
        if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || p.z <= 0.05f) continue;
        us.push_back(p.x / p.z);
        vs.push_back(p.y / p.z);
    }
    if(us.size() < 1000) return result;

    float uMin = percentile(us, 0.005f);
    float uMax = percentile(us, 0.995f);
    float vMin = percentile(vs, 0.005f);
    float vMax = percentile(vs, 0.995f);
    if(uMax <= uMin || vMax <= vMin) return result;

    auto cellOf = [&](const PointXYZ &lp, int &x, int &y) -> bool {
        if(!std::isfinite(lp.x) || !std::isfinite(lp.y) || !std::isfinite(lp.z) || lp.z <= 0.05f) return false;
        float u = lp.x / lp.z;
        float v = lp.y / lp.z;
        float fx = (u - uMin) / (uMax - uMin);
        float fy = (v - vMin) / (vMax - vMin);
        x = static_cast<int>(std::floor(fx * static_cast<float>(gridW)));
        y = static_cast<int>(std::floor(fy * static_cast<float>(gridH)));
        if(x < 0 || x >= gridW || y < 0 || y >= gridH) return false;
        return true;
    };

    auto at = [gridW](int yy, int xx) -> size_t { return static_cast<size_t>(yy) * gridW + xx; };
    std::vector<int> pointIndex(static_cast<size_t>(gridW) * gridH, -1);
    std::vector<float> rangeZ(static_cast<size_t>(gridW) * gridH, std::numeric_limits<float>::infinity());
    std::vector<unsigned char> roiMask(static_cast<size_t>(gridW) * gridH, 0);

    for(size_t i = 0; i < local.size(); ++i) {
        int x = 0, y = 0;
        if(!cellOf(local[i], x, y)) continue;
        size_t pix = at(y, x);
        if(local[i].z < rangeZ[pix]) {
            pointIndex[pix] = static_cast<int>(i);
            rangeZ[pix] = local[i].z;
        }
    }

    for(size_t i = 0; i < local.size(); ++i) {
        if(!insideRoi(registered[i], roi)) continue;
        result.roiRaw.push_back(registered[i]);
        int x = 0, y = 0;
        if(!cellOf(local[i], x, y)) continue;
        size_t pix = at(y, x);
        if(pointIndex[pix] == static_cast<int>(i)) roiMask[pix] = 1;
    }

    cv::Mat roiImage(gridH, gridW, CV_8UC1, roiMask.data());
    cv::Mat eroded;
    if(params.erodePixels > 0) {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT,
                                                   cv::Size(params.erodePixels * 2 + 1, params.erodePixels * 2 + 1));
        cv::erode(roiImage, eroded, kernel);
    }
    else {
        eroded = roiImage.clone();
    }

    std::vector<unsigned char> remove(static_cast<size_t>(gridW) * gridH, 0);
    for(int y = 1; y < gridH - 1; ++y) {
        for(int x = 1; x < gridW - 1; ++x) {
            size_t pix = at(y, x);
            if(!roiMask[pix]) continue;
            int pi = pointIndex[pix];
            if(pi < 0) continue;
            const PointXYZ &wp = registered[static_cast<size_t>(pi)];
            if(wp.z < params.minWorldZ) continue;

            bool inEdgeBand = (eroded.at<unsigned char>(y, x) == 0);
            bool hasJump = false;
            int roiNeighbors5x5 = 0;
            for(int dy = -2; dy <= 2; ++dy) {
                for(int dx = -2; dx <= 2; ++dx) {
                    if(dx == 0 && dy == 0) continue;
                    int yy = y + dy;
                    int xx = x + dx;
                    if(yy < 0 || yy >= gridH || xx < 0 || xx >= gridW) continue;
                    size_t npix = at(yy, xx);
                    if(roiMask[npix]) ++roiNeighbors5x5;
                    if(std::abs(dx) <= 1 && std::abs(dy) <= 1 && pointIndex[npix] >= 0) {
                        float diffMm = std::abs(rangeZ[pix] - rangeZ[npix]) * 1000.0f;
                        if(diffMm >= static_cast<float>(params.depthJumpMm)) hasJump = true;
                    }
                }
            }
            bool weakSupport = roiNeighbors5x5 < params.roiNeighbor5x5Min;
            if((hasJump && (inEdgeBand || weakSupport))
               || (params.removeWeakBoundaryWithoutJump && inEdgeBand && weakSupport)) {
                remove[pix] = 1;
            }
        }
    }

    result.kept.reserve(result.roiRaw.size());
    for(size_t i = 0; i < registered.size(); ++i) {
        if(!insideRoi(registered[i], roi)) continue;
        int x = 0, y = 0;
        bool pointInRemovedCell = false;
        if(cellOf(local[i], x, y)) {
            pointInRemovedCell = (remove[at(y, x)] != 0);
        }
        if(pointInRemovedCell) result.removed.push_back(registered[i]);
        else result.kept.push_back(registered[i]);
    }
    result.mappedPoints = registered.size();
    result.validDepthPixels = local.size();
    return result;
}

CameraResult trimOneCamera(const CameraFiles &files, const Roi &roi, const TrimParams &params) {
    CameraResult result;

    cv::Mat depth = cv::imread(files.depthPath, cv::IMREAD_UNCHANGED);
    if(depth.empty() || depth.type() != CV_16UC1) {
        std::cerr << "[Error] bad depth PNG: " << files.depthPath << std::endl;
        return result;
    }

    std::vector<PointXYZ> registered;
    std::string error;
    if(!loadPCD(files.registeredPath, registered, error)) {
        std::cerr << "[Error] " << error << std::endl;
        return result;
    }

    const int w = depth.cols;
    const int h = depth.rows;
    const uint16_t *depthData = depth.ptr<uint16_t>(0);
    std::vector<int> pointIndex(static_cast<size_t>(w) * h, -1);
    std::vector<unsigned char> roiMask(static_cast<size_t>(w) * h, 0);
    std::vector<unsigned char> validMask(static_cast<size_t>(w) * h, 0);

    size_t p = 0;
    for(int y = 0; y < h; ++y) {
        for(int x = 0; x < w; ++x) {
            size_t pix = static_cast<size_t>(y) * w + x;
            if(depthData[pix] == 0) continue;
            ++result.validDepthPixels;
            if(p >= registered.size()) continue;
            pointIndex[pix] = static_cast<int>(p);
            validMask[pix] = 1;
            if(insideRoi(registered[p], roi)) {
                roiMask[pix] = 1;
                result.roiRaw.push_back(registered[p]);
            }
            ++p;
        }
    }
    result.mappedPoints = p;

    if(result.validDepthPixels != registered.size()) {
        std::cerr << "[Warn] " << files.sn
                  << " valid-depth pixels=" << result.validDepthPixels
                  << " but registered PCD points=" << registered.size()
                  << ". Use local range-grid fallback instead of unsafe depth-PNG mapping." << std::endl;
        return trimOneCameraByLocalRangeGrid(files, roi, params, w, h);
    }

    cv::Mat roiImage(h, w, CV_8UC1, roiMask.data());
    cv::Mat eroded;
    if(params.erodePixels > 0) {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT,
                                                   cv::Size(params.erodePixels * 2 + 1, params.erodePixels * 2 + 1));
        cv::erode(roiImage, eroded, kernel);
    }
    else {
        eroded = roiImage.clone();
    }

    auto at = [w](int yy, int xx) -> size_t { return static_cast<size_t>(yy) * w + xx; };
    std::vector<unsigned char> remove(static_cast<size_t>(w) * h, 0);

    for(int y = 1; y < h - 1; ++y) {
        for(int x = 1; x < w - 1; ++x) {
            size_t pix = at(y, x);
            if(!roiMask[pix]) continue;
            int pi = pointIndex[pix];
            if(pi < 0 || static_cast<size_t>(pi) >= registered.size()) continue;

            const PointXYZ &wp = registered[static_cast<size_t>(pi)];
            if(wp.z < params.minWorldZ) continue;

            bool inEdgeBand = (eroded.at<unsigned char>(y, x) == 0);
            uint16_t d0 = depthData[pix];
            if(d0 == 0) continue;

            bool hasJump = false;
            int roiNeighbors5x5 = 0;
            for(int dy = -2; dy <= 2; ++dy) {
                for(int dx = -2; dx <= 2; ++dx) {
                    if(dx == 0 && dy == 0) continue;
                    int yy = y + dy;
                    int xx = x + dx;
                    if(yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                    size_t npix = at(yy, xx);
                    if(roiMask[npix]) ++roiNeighbors5x5;
                    if(std::abs(dx) <= 1 && std::abs(dy) <= 1) {
                        uint16_t dn = depthData[npix];
                        if(dn != 0 && std::abs(static_cast<int>(d0) - static_cast<int>(dn)) >= params.depthJumpMm) {
                            hasJump = true;
                        }
                    }
                }
            }

            bool weakSupport = roiNeighbors5x5 < params.roiNeighbor5x5Min;
            if(hasJump && (inEdgeBand || weakSupport)) {
                remove[pix] = 1;
            }
        }
    }

    result.kept.reserve(result.roiRaw.size());
    for(int y = 0; y < h; ++y) {
        for(int x = 0; x < w; ++x) {
            size_t pix = at(y, x);
            if(!roiMask[pix]) continue;
            int pi = pointIndex[pix];
            if(pi < 0 || static_cast<size_t>(pi) >= registered.size()) continue;
            if(remove[pix]) result.removed.push_back(registered[static_cast<size_t>(pi)]);
            else result.kept.push_back(registered[static_cast<size_t>(pi)]);
        }
    }

    return result;
}

} // namespace

int main(int argc, char **argv) {
    if(argc < 2) {
        std::cout << "Usage:\n"
                  << "  DepthEdgeTrimOffline.exe <capture_dir>\n\n"
                  << "Example:\n"
                  << "  DepthEdgeTrimOffline.exe \"E:\\Orbbec\\...\\data\\20260507_202636_pig001\"\n";
        return 1;
    }

    std::string root = argv[1];
    Roi roi;
    std::vector<CameraFiles> cameras = {
        { "CL87B53001A", joinPath(joinPath(root, "CL87B53001A"), "depth\\00000.png"),
                         joinPath(joinPath(root, "CL87B53001A"), "pointcloud\\00000.pcd"),
                         joinPath(joinPath(root, "CL87B53001A"), "pointcloud_registered\\00000.pcd") },
        { "CL87B53003T", joinPath(joinPath(root, "CL87B53003T"), "depth\\00000.png"),
                         joinPath(joinPath(root, "CL87B53003T"), "pointcloud\\00000.pcd"),
                         joinPath(joinPath(root, "CL87B53003T"), "pointcloud_registered\\00000.pcd") },
        { "CL87B53003Z", joinPath(joinPath(root, "CL87B53003Z"), "depth\\00000.png"),
                         joinPath(joinPath(root, "CL87B53003Z"), "pointcloud\\00000.pcd"),
                         joinPath(joinPath(root, "CL87B53003Z"), "pointcloud_registered\\00000.pcd") }
    };

    std::vector<TrimParams> variants = {
        { "01_conservative",    80, 0.12f, 10, 1, false },
        { "02_medium",          60, 0.08f, 14, 1, false },
        { "03_strong",          45, 0.06f, 18, 1, true  },
        { "04_boundary_strong",  35, 0.08f, 22, 2, true  }
    };

    std::string outDir = joinPath(root, "offline_depth_edge_trim_cpp");
    ensureDir(outDir);

    std::string error;
    std::vector<PointXYZ> mergedRoiRaw;
    bool wroteRaw = false;

    std::ofstream report(joinPath(outDir, "edge_trim_report.txt").c_str());
    report << "DepthEdgeTrimOffline report\n"
           << "capture_dir=" << root << "\n"
           << "ROI x=[" << roi.xMin << "," << roi.xMax << "]"
           << " y=[" << roi.yMin << "," << roi.yMax << "]"
           << " z=[" << roi.zMin << "," << roi.zMax << "]\n\n";

    for(const auto &params : variants) {
        std::vector<PointXYZ> mergedKept;
        std::vector<PointXYZ> mergedRemoved;
        std::vector<PointXYZ> thisRaw;

        report << "[" << params.name << "]"
               << " depthJumpMm=" << params.depthJumpMm
               << " minWorldZ=" << params.minWorldZ
               << " roiNeighbor5x5Min=" << params.roiNeighbor5x5Min
               << " erodePixels=" << params.erodePixels
               << " weakBoundaryNoJump=" << (params.removeWeakBoundaryWithoutJump ? 1 : 0) << "\n";
        std::cout << "\n[" << params.name << "]" << std::endl;

        for(const auto &cam : cameras) {
            CameraResult r = trimOneCamera(cam, roi, params);
            appendPoints(thisRaw, r.roiRaw);
            appendPoints(mergedKept, r.kept);
            appendPoints(mergedRemoved, r.removed);

            std::string camDir = joinPath(outDir, cam.sn);
            ensureDir(camDir);
            savePCD(joinPath(camDir, params.name + "_kept.pcd"), r.kept, error);
            savePCD(joinPath(camDir, params.name + "_removed_debug.pcd"), r.removed, error);

            std::cout << "  " << cam.sn
                      << " validDepth=" << r.validDepthPixels
                      << " roi=" << r.roiRaw.size()
                      << " kept=" << r.kept.size()
                      << " removed=" << r.removed.size() << std::endl;
            report << "  " << cam.sn
                   << " validDepth=" << r.validDepthPixels
                   << " mapped=" << r.mappedPoints
                   << " roi=" << r.roiRaw.size()
                   << " kept=" << r.kept.size()
                   << " removed=" << r.removed.size() << "\n";
        }

        if(!wroteRaw) {
            mergedRoiRaw = thisRaw;
            savePCD(joinPath(outDir, "00_roi_raw_merged.pcd"), mergedRoiRaw, error);
            wroteRaw = true;
        }

        savePCD(joinPath(outDir, params.name + "_merged_kept.pcd"), mergedKept, error);
        savePCD(joinPath(outDir, params.name + "_merged_removed_debug.pcd"), mergedRemoved, error);
        report << "  merged roi=" << thisRaw.size()
               << " kept=" << mergedKept.size()
               << " removed=" << mergedRemoved.size() << "\n\n";
        std::cout << "  merged roi=" << thisRaw.size()
                  << " kept=" << mergedKept.size()
                  << " removed=" << mergedRemoved.size() << std::endl;
    }

    report.close();
    std::cout << "\nOutput: " << outDir << std::endl;
    return 0;
}
