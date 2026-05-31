/**
 * Orbbec Femto Bolt - Auto Calibration Tool
 *
 * State machine:
 *   DETECTING  -> wait until all 3 cameras are connected
 *   STREAMING  -> cameras started, auto-capture as board moves
 *   CAPTURING  -> auto-collects samples when board is stable + moved enough
 *   DONE       -> calibration complete, press C to compute, ESC to exit
 *
 * Auto-capture: slowly rotate the ChArUco board; the program automatically
 * captures when all required cameras see it stably and the board has moved
 * >30px from the last capture. A green flash confirms each capture.
 */

#include "libobsensor/ObSensor.hpp"
#include "libobsensor/hpp/Error.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/aruco/charuco.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <direct.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <chrono>
#include <thread>

#ifndef MULTI_CAM_CALIB_DEPTH_W
#define MULTI_CAM_CALIB_DEPTH_W 512
#endif
#ifndef MULTI_CAM_CALIB_DEPTH_H
#define MULTI_CAM_CALIB_DEPTH_H 512
#endif

// ===================== CONFIG =====================
// TOP = 中心桥梁相机（世界系原点），LEFT/RIGHT 分两个阶段分别与 TOP 标定
const std::string SN_TOP   = "CL87B53001A";
const std::string SN_LEFT  = "CL87B53003T";
const std::string SN_RIGHT = "CL87B53003Z";
const int         EXPECTED_CAM_COUNT = 3;

// ChArUco 板：8列 x 6行方格，方格边长 64mm，Marker 边长 47mm，DICT_5X5_100
const int   CHARUCO_SQUARES_X  = 8;
const int   CHARUCO_SQUARES_Y  = 6;
const float CHARUCO_SQUARE_LEN = 64.0f;  // mm
const float CHARUCO_MARKER_LEN = 47.0f;  // mm
const int   MAX_CHARUCO_CORNERS = (CHARUCO_SQUARES_X - 1) * (CHARUCO_SQUARES_Y - 1);

const std::string OUTPUT_FILE = "C:/Users/Guadalajara/Desktop/rotated_new.txt";
const int MIN_CAPTURES   = 8;
const int IDEAL_CAPTURES = 15;

// 采样质量控制：仍然使用原来的 ChArUco->solvePnP->D2C->SVD 流程，只拒绝明显不可靠的样本。
const int    QUALITY_MIN_CORNERS          = 12;
const double QUALITY_MAX_REPROJ_ERR_PX    = 1.50;
const double QUALITY_MIN_EDGE_MARGIN_PX   = 25.0;
const double QUALITY_MIN_BOARD_AREA_RATIO = 0.006;
const double COMPUTE_MAX_REPROJ_ERR_PX    = 1.50;
const double COMPUTE_MIN_INLIER_FRAMES    = 3;

// 四阶段：Stage0=LEFT↔TOP, Stage1=RIGHT↔TOP, Stage2=LEFT↔RIGHT, Stage3=World对齐
enum CalibStage { STAGE_LEFT_TOP = 0, STAGE_RIGHT_TOP = 1, STAGE_LEFT_RIGHT = 2, STAGE_ALL_THREE = 3, STAGE_WORLD = 4, STAGE_READY = 5 };
// ==================================================

static bool g_running = true;
BOOL WINAPI ConsoleHandler(DWORD signal) {
    if (signal == CTRL_C_EVENT || signal == CTRL_CLOSE_EVENT) { g_running = false; return TRUE; }
    return FALSE;
}

// ---- App State Machine ----
enum AppState { STATE_DETECTING, STATE_STREAMING, STATE_CAPTURING, STATE_DONE };

// ---- Camera Instance ----
struct CamInstance {
    std::string                   sn;
    std::string                   role;       // "Master" / "Slave1" / "Slave2" / "Unknown"
    std::shared_ptr<ob::Device>   dev;
    std::shared_ptr<ob::Pipeline> pipe;
    cv::Mat currentColor;
    cv::Mat currentDepth;
    cv::Mat colorK;
    cv::Mat colorDist;
    cv::Mat d2c_R;
    cv::Mat d2c_t;
    float   depthScale;
    bool    paramsValid;
    bool    streaming;
};

// ---- Calibration Capture ----
struct CamPose {
    std::string sn;
    cv::Mat rvec, tvec;
    std::vector<cv::Point2f> corners;
    std::vector<int> cornerIds;
    int cornerCount;
    double reprojErrPx;
    double edgeMarginPx;
    double boardAreaRatio;
    double qualityScore;
    bool qualityOK;
    bool valid;
};
struct CalibCapture {
    std::vector<CamPose> poses;
    double minQualityScore;
    double maxReprojErrPx;
};

// ---- Calibration Result ----
struct CalibResult {
    std::string sn;
    cv::Mat     T_world_depth;   // 4x4 CV_64F
    double      rmsError;
    std::string quality;
};

// ===================== HELPERS =====================

std::string roleFromSn(const std::string& sn) {
    if (sn == SN_TOP)   return "TOP";
    if (sn == SN_LEFT)  return "LEFT";
    if (sn == SN_RIGHT) return "RIGHT";
    return "Unknown";
}

// boardCorners3D[id] 由 charucoBoard.getChessboardCorners() 提供

cv::Mat buildTransform44(const cv::Mat& rvec, const cv::Mat& tvec) {
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
    R.copyTo(T(cv::Rect(0, 0, 3, 3)));
    T.at<double>(0, 3) = tvec.at<double>(0);
    T.at<double>(1, 3) = tvec.at<double>(1);
    T.at<double>(2, 3) = tvec.at<double>(2);
    return T;
}

cv::Mat buildD2CTransform44(const OBD2CTransform& d2c) {
    cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            T.at<double>(r, c) = d2c.rot[r * 3 + c];
    T.at<double>(0, 3) = d2c.trans[0] / 1000.0;
    T.at<double>(1, 3) = d2c.trans[1] / 1000.0;
    T.at<double>(2, 3) = d2c.trans[2] / 1000.0;
    return T;
}

// Rigid body inverse: inv([R|t; 0|1]) = [R^T | -R^T*t; 0 | 1]
// This NEVER produces NaN (unlike cv::Mat::inv which uses LU decomposition)
cv::Mat invertRigidTransform44(const cv::Mat& T) {
    cv::Mat result = cv::Mat::eye(4, 4, CV_64F);
    cv::Mat R = T(cv::Rect(0, 0, 3, 3));
    cv::Mat Rt = R.t();  // R transpose = R inverse for rotation
    Rt.copyTo(result(cv::Rect(0, 0, 3, 3)));
    cv::Mat t = (cv::Mat_<double>(3, 1) << T.at<double>(0,3), T.at<double>(1,3), T.at<double>(2,3));
    cv::Mat negRtT = -Rt * t;
    result.at<double>(0, 3) = negRtT.at<double>(0);
    result.at<double>(1, 3) = negRtT.at<double>(1);
    result.at<double>(2, 3) = negRtT.at<double>(2);
    return result;
}

// Check if a 4x4 matrix has any NaN or Inf
bool isValidTransform44(const cv::Mat& T) {
    if (T.rows != 4 || T.cols != 4) return false;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            if (std::isnan(T.at<double>(r, c)) || std::isinf(T.at<double>(r, c)))
                return false;
    return true;
}

// Check if D2C rotation diagonal is reasonable (near 1.0 = near identity)
bool isValidD2C(const OBD2CTransform& d2c) {
    for (int i = 0; i < 9; ++i)
        if (std::isnan(d2c.rot[i]) || std::isinf(d2c.rot[i])) return false;
    for (int i = 0; i < 3; ++i)
        if (std::isnan(d2c.trans[i]) || std::isinf(d2c.trans[i])) return false;
    // Diagonal of rotation should be near 1.0 for a valid near-identity D2C
    double diag = d2c.rot[0] + d2c.rot[4] + d2c.rot[8];
    if (diag < 1.0 || diag > 3.1) return false;  // trace of R: valid range [1, 3]
    return true;
}

cv::Mat buildIntrinsicMat(const OBCameraIntrinsic& intr) {
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = intr.fx;
    K.at<double>(1, 1) = intr.fy;
    K.at<double>(0, 2) = intr.cx;
    K.at<double>(1, 2) = intr.cy;
    return K;
}

cv::Mat buildDistCoeffs(const OBCameraDistortion& dist) {
    return (cv::Mat_<double>(8, 1) <<
        dist.k1, dist.k2, dist.p1, dist.p2,
        dist.k3, dist.k4, dist.k5, dist.k6);
}

static std::vector<cv::Point3f> matchedObjectPoints(const std::vector<int>& ids,
                                                    const std::vector<cv::Point3f>& boardCorners3D) {
    std::vector<cv::Point3f> objPts;
    objPts.reserve(ids.size());
    for (int id : ids) {
        if (id >= 0 && id < (int)boardCorners3D.size())
            objPts.push_back(boardCorners3D[id]);
    }
    return objPts;
}

static double meanReprojectionError(const std::vector<cv::Point3f>& objPts,
                                    const std::vector<cv::Point2f>& imgPts,
                                    const cv::Mat& rvec,
                                    const cv::Mat& tvec,
                                    const cv::Mat& K,
                                    const cv::Mat& dist) {
    if (objPts.empty() || objPts.size() != imgPts.size()) return 999.0;
    std::vector<cv::Point2f> reproj;
    cv::projectPoints(objPts, rvec, tvec, K, dist, reproj);
    double err = 0.0;
    for (size_t i = 0; i < objPts.size(); ++i) {
        double dx = reproj[i].x - imgPts[i].x;
        double dy = reproj[i].y - imgPts[i].y;
        err += std::sqrt(dx * dx + dy * dy);
    }
    return err / objPts.size();
}

static void evaluatePoseQuality(const CamInstance& cam,
                                CamPose& pose,
                                const std::vector<cv::Point3f>& boardCorners3D) {
    pose.cornerCount = (int)pose.corners.size();
    pose.reprojErrPx = 999.0;
    pose.edgeMarginPx = 0.0;
    pose.boardAreaRatio = 0.0;
    pose.qualityScore = 0.0;
    pose.qualityOK = false;

    if (!cam.paramsValid || pose.cornerCount < 4 || pose.corners.size() != pose.cornerIds.size())
        return;

    std::vector<cv::Point3f> objPts;
    std::vector<cv::Point2f> imgPts;
    objPts.reserve(pose.cornerIds.size());
    imgPts.reserve(pose.cornerIds.size());
    for (size_t i = 0; i < pose.cornerIds.size(); ++i) {
        int id = pose.cornerIds[i];
        if (id >= 0 && id < (int)boardCorners3D.size()) {
            objPts.push_back(boardCorners3D[id]);
            imgPts.push_back(pose.corners[i]);
        }
    }
    pose.cornerCount = (int)objPts.size();
    if (pose.cornerCount < 4) return;

    cv::Mat rvec, tvec;
    if (!cv::solvePnP(objPts, imgPts, cam.colorK, cam.colorDist, rvec, tvec))
        return;
    if (tvec.at<double>(2) < 100.0) return;

    pose.rvec = rvec.clone();
    pose.tvec = tvec.clone();
    pose.reprojErrPx = meanReprojectionError(objPts, imgPts, rvec, tvec, cam.colorK, cam.colorDist);

    double minMargin = 1e9;
    int w = cam.currentColor.empty() ? 1920 : cam.currentColor.cols;
    int h = cam.currentColor.empty() ? 1080 : cam.currentColor.rows;
    for (const auto& p : imgPts) {
        minMargin = std::min(minMargin, (double)p.x);
        minMargin = std::min(minMargin, (double)p.y);
        minMargin = std::min(minMargin, (double)(w - 1) - p.x);
        minMargin = std::min(minMargin, (double)(h - 1) - p.y);
    }
    pose.edgeMarginPx = std::max(0.0, minMargin);

    std::vector<cv::Point2f> hull;
    cv::convexHull(imgPts, hull);
    if (hull.size() >= 3)
        pose.boardAreaRatio = std::abs(cv::contourArea(hull)) / std::max(1.0, (double)w * h);

    double cornerScore = 30.0 * std::min(1.0, pose.cornerCount / (double)MAX_CHARUCO_CORNERS);
    double reprojScore = 40.0 * std::max(0.0, 1.0 - pose.reprojErrPx / 2.0);
    double marginScore = 15.0 * std::min(1.0, pose.edgeMarginPx / 80.0);
    double areaScore = 15.0 * std::min(1.0, pose.boardAreaRatio / 0.025);
    pose.qualityScore = cornerScore + reprojScore + marginScore + areaScore;

    pose.qualityOK =
        pose.cornerCount >= QUALITY_MIN_CORNERS &&
        pose.reprojErrPx <= QUALITY_MAX_REPROJ_ERR_PX &&
        pose.edgeMarginPx >= QUALITY_MIN_EDGE_MARGIN_PX &&
        pose.boardAreaRatio >= QUALITY_MIN_BOARD_AREA_RATIO;
}

static bool solveRigidSVD(const std::vector<cv::Point3d>& srcPts,
                          const std::vector<cv::Point3d>& dstPts,
                          cv::Mat& R_svd,
                          cv::Mat& t_svd) {
    int Npts = (int)srcPts.size();
    if (Npts < 3 || dstPts.size() != srcPts.size()) return false;

    cv::Mat cm = cv::Mat::zeros(3,1,CV_64F), cs = cv::Mat::zeros(3,1,CV_64F);
    for (int j = 0; j < Npts; ++j) {
        cm.at<double>(0) += dstPts[j].x; cm.at<double>(1) += dstPts[j].y; cm.at<double>(2) += dstPts[j].z;
        cs.at<double>(0) += srcPts[j].x; cs.at<double>(1) += srcPts[j].y; cs.at<double>(2) += srcPts[j].z;
    }
    cm /= Npts; cs /= Npts;

    cv::Mat H = cv::Mat::zeros(3,3,CV_64F);
    for (int j = 0; j < Npts; ++j) {
        cv::Mat pm = (cv::Mat_<double>(3,1) <<
            dstPts[j].x - cm.at<double>(0),
            dstPts[j].y - cm.at<double>(1),
            dstPts[j].z - cm.at<double>(2));
        cv::Mat ps = (cv::Mat_<double>(3,1) <<
            srcPts[j].x - cs.at<double>(0),
            srcPts[j].y - cs.at<double>(1),
            srcPts[j].z - cs.at<double>(2));
        H += ps * pm.t();
    }

    cv::SVD svd(H);
    R_svd = svd.vt.t() * svd.u.t();
    if (cv::determinant(R_svd) < 0) {
        cv::Mat vtf = svd.vt.clone();
        vtf.row(2) *= -1;
        R_svd = vtf.t() * svd.u.t();
    }
    t_svd = cm - R_svd * cs;
    return true;
}

cv::Mat averageTransforms(const std::vector<cv::Mat>& transforms) {
    if (transforms.empty()) return cv::Mat::eye(4, 4, CV_64F);
    if (transforms.size() == 1) return transforms[0].clone();
    cv::Vec3d avgT(0, 0, 0);
    cv::Mat sumRvec = cv::Mat::zeros(3, 1, CV_64F);
    for (size_t i = 0; i < transforms.size(); ++i) {
        avgT[0] += transforms[i].at<double>(0, 3);
        avgT[1] += transforms[i].at<double>(1, 3);
        avgT[2] += transforms[i].at<double>(2, 3);
        cv::Mat R = transforms[i](cv::Rect(0, 0, 3, 3));
        cv::Mat rv;
        cv::Rodrigues(R, rv);
        sumRvec += rv;
    }
    double n = (double)transforms.size();
    avgT *= (1.0 / n);
    sumRvec *= (1.0 / n);
    cv::Mat avgR;
    cv::Rodrigues(sumRvec, avgR);
    cv::Mat result = cv::Mat::eye(4, 4, CV_64F);
    avgR.copyTo(result(cv::Rect(0, 0, 3, 3)));
    result.at<double>(0, 3) = avgT[0];
    result.at<double>(1, 3) = avgT[1];
    result.at<double>(2, 3) = avgT[2];
    return result;
}

bool saveTransformsToFile(const std::string& path,
                          const std::vector<CalibResult>& results,
                          const cv::Mat& worldAlign = cv::Mat()) {
    std::ofstream out(path);
    if (!out.is_open()) return false;
    bool haveAlign = !worldAlign.empty() && worldAlign.rows == 4 && worldAlign.cols == 4;
    for (size_t i = 0; i < results.size(); ++i) {
        const cv::Mat& T = results[i].T_world_depth;
        out << results[i].sn << "\n";
        for (int r = 0; r < 4; ++r) {
            out << std::fixed << std::setprecision(12);
            for (int c = 0; c < 4; ++c) {
                if (c > 0) out << " ";
                out << T.at<double>(r, c);
            }
            out << "\n";
        }
        if (haveAlign) {
            out << "\n[align]\n";
            for (int r = 0; r < 4; ++r) {
                out << std::fixed << std::setprecision(12);
                for (int c = 0; c < 4; ++c) {
                    if (c > 0) out << " ";
                    out << worldAlign.at<double>(r, c);
                }
                out << "\n";
            }
        }
        out << "\n";
    }
    return true;
}

// ===================== DRAWING UTILS =====================

const cv::Scalar COL_GREEN  (0, 255, 0);
const cv::Scalar COL_RED    (0, 0, 255);
const cv::Scalar COL_YELLOW (0, 220, 255);
const cv::Scalar COL_CYAN   (255, 220, 0);
const cv::Scalar COL_WHITE  (255, 255, 255);
const cv::Scalar COL_GRAY   (160, 160, 160);
const cv::Scalar COL_BG     (40, 40, 40);
const cv::Scalar COL_BANNER (30, 30, 30);

void drawTextCenter(cv::Mat& img, const std::string& text, int y,
                    double scale, cv::Scalar color, int thickness = 2) {
    int baseline = 0;
    cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
    cv::putText(img, text, cv::Point((img.cols - sz.width) / 2, y),
        cv::FONT_HERSHEY_SIMPLEX, scale, color, thickness);
}

void drawProgressBar(cv::Mat& img, int x, int y, int w, int h,
                     int current, int total, cv::Scalar fillColor) {
    cv::rectangle(img, cv::Rect(x, y, w, h), COL_GRAY, 1);
    if (total > 0 && current > 0) {
        int fillW = std::min(w, (int)((float)current / total * w));
        cv::rectangle(img, cv::Rect(x + 1, y + 1, fillW - 2, h - 2), fillColor, cv::FILLED);
    }
}

// ===================== DETECTION SCREEN =====================

cv::Mat drawDetectionScreen(int width, int height,
                            const std::vector<std::string>& expectedSNs,
                            const std::vector<std::string>& foundSNs) {
    cv::Mat screen(height, width, CV_8UC3, COL_BG);

    drawTextCenter(screen, "Orbbec Femto Bolt - Auto Calibration", 60, 1.2, COL_WHITE, 3);
    drawTextCenter(screen, "Detecting cameras...", 110, 0.8, COL_YELLOW);

    int startY = 170;
    for (size_t i = 0; i < expectedSNs.size(); ++i) {
        const std::string& sn = expectedSNs[i];
        std::string role = roleFromSn(sn);
        bool found = false;
        for (size_t j = 0; j < foundSNs.size(); ++j)
            if (foundSNs[j] == sn) { found = true; break; }

        std::string line = "  [" + (found ? std::string("OK") : std::string("..")) + "]  "
                         + role + "  (" + sn + ")";
        cv::Scalar color = found ? COL_GREEN : COL_RED;
        cv::putText(screen, line, cv::Point(width / 2 - 280, startY + (int)i * 50),
            cv::FONT_HERSHEY_SIMPLEX, 0.85, color, 2);
    }

    std::string countText = std::to_string(foundSNs.size()) + " / "
                          + std::to_string(expectedSNs.size()) + " connected";
    drawTextCenter(screen, countText, startY + (int)expectedSNs.size() * 50 + 30, 0.75, COL_CYAN);

    drawTextCenter(screen, "Please connect all cameras via USB. Auto-retry every 2s.",
        height - 40, 0.6, COL_GRAY);

    return screen;
}

// ===================== MAIN =====================

int main() {
    // 禁用 OpenCV videoio 的 MSMF/DirectShow 后端，避免和 Orbbec SDK 抢 USB 摄像头
    _putenv("OPENCV_VIDEOIO_PRIORITY_MSMF=0");
    _putenv("OPENCV_VIDEOIO_PRIORITY_DSHOW=0");

    SetConsoleCtrlHandler(ConsoleHandler, TRUE);

    const int WIN_W = 1920, WIN_H = 540;
    cv::namedWindow("AutoCalibration", cv::WINDOW_NORMAL);
    cv::resizeWindow("AutoCalibration", WIN_W, WIN_H);

    std::vector<std::string> expectedSNs = { SN_TOP, SN_LEFT, SN_RIGHT };
    cv::aruco::Dictionary aruco_dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_5X5_100);
    cv::aruco::CharucoBoard charucoBoard(
        cv::Size(CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
        CHARUCO_SQUARE_LEN, CHARUCO_MARKER_LEN, aruco_dict);
    cv::aruco::CharucoParameters charucoParams;
    charucoParams.tryRefineMarkers = true;
    cv::aruco::CharucoDetector charucoDetector(charucoBoard, charucoParams);
    const std::vector<cv::Point3f> boardCorners3D = charucoBoard.getChessboardCorners();

    AppState state = STATE_DETECTING;
    std::vector<CamInstance> cams;
    // captureStages[0] = LEFT<->TOP 的样本；captureStages[1] = RIGHT<->TOP 的样本
    std::vector<CalibCapture> captureStages[4];
    CalibStage currentStage = STAGE_LEFT_TOP;
    std::vector<CalibResult> calibResults;
    std::string statusMsg;

    // World 对齐：TOP 看到地面上的 ChArUco 板得到的 4x4 变换（TOP depth → 世界）
    cv::Mat worldAlign;           // 未对齐时为空
    bool    worldAlignValid = false;
    cv::Mat worldAlignPreview;    // Stage3 实时预览用（TOP 当前帧的板姿）
    bool    worldPreviewValid = false;

    // 连续自动采集状态
    int    autoStableFrames  = 0;
    int    autoCooldownFrames = 0;
    int    autoFlashFrames   = 0;
    const int AUTO_STABLE_MIN   = 5;   // 连续稳定检测帧数 (~0.17s @30fps)
    const int AUTO_COOLDOWN_MAX = 12;  // 采集后冷却帧数 (~0.4s)
    const int AUTO_FLASH_MAX    = 6;   // 闪光持续帧数

    ob::Context context;
    context.setLoggerSeverity(OB_LOG_SEVERITY_WARN);

    std::cout << "============================================\n"
              << "  MultiCamCalib - Staged Pairwise (TOP bridge)\n"
              << "============================================\n"
              << "  TOP   = " << SN_TOP   << "\n"
              << "  LEFT  = " << SN_LEFT  << "\n"
              << "  RIGHT = " << SN_RIGHT << "\n"
              << "  ChArUco = " << CHARUCO_SQUARES_X << "x" << CHARUCO_SQUARES_Y
              << " square=" << CHARUCO_SQUARE_LEN << "mm marker=" << CHARUCO_MARKER_LEN << "mm\n"
              << "  Output= " << OUTPUT_FILE << "\n"
              << "  Mode  = AUTO-CAPTURE (rotate board slowly, no key needed)\n"
              << "  Stages: [0] L-T  [1] R-T  [2] L-R  [3] WORLD align\n"
              << "============================================\n" << std::endl;

    while (g_running) {

        // ========== STATE: DETECTING ==========
        if (state == STATE_DETECTING) {
            std::vector<std::string> foundSNs;
            try {
                auto devList = context.queryDeviceList();
                for (uint32_t i = 0; i < devList->deviceCount(); ++i) {
                    try {
                        auto dev = devList->getDevice(i);
                        std::string sn = dev->getDeviceInfo()->serialNumber();
                        if (sn.empty() || sn == "CL000000000") continue;
                        for (size_t j = 0; j < expectedSNs.size(); ++j)
                            if (expectedSNs[j] == sn) { foundSNs.push_back(sn); break; }
                    } catch (...) {}
                }
            } catch (...) {}

            cv::Mat screen = drawDetectionScreen(WIN_W, WIN_H, expectedSNs, foundSNs);
            cv::imshow("AutoCalibration", screen);
            int key = cv::waitKey(100);
            if (key == 27) break;

            if ((int)foundSNs.size() >= EXPECTED_CAM_COUNT) {
                std::cout << "[OK] All " << EXPECTED_CAM_COUNT << " cameras detected. Starting...\n" << std::endl;

                // -- Start cameras --
                auto devList = context.queryDeviceList();
                std::vector<std::shared_ptr<ob::Device>> primaryDevs, secondaryDevs;
                for (uint32_t i = 0; i < devList->deviceCount(); ++i) {
                    auto dev = devList->getDevice(i);
                    std::string sn = dev->getDeviceInfo()->serialNumber();
                    if (sn.empty() || sn == "CL000000000") continue;

                    // 标定不需要严格硬件同步，用 FREE_RUN 让每台独立出帧
                    OBMultiDeviceSyncConfig syncCfg;
                    memset(&syncCfg, 0, sizeof(syncCfg));
                    syncCfg.syncMode = OB_MULTI_DEVICE_SYNC_MODE_FREE_RUN;
                    dev->setMultiDeviceSyncConfig(syncCfg);

                    if (sn == SN_TOP) {
                        primaryDevs.push_back(dev);
                    } else if (sn == SN_LEFT || sn == SN_RIGHT) {
                        secondaryDevs.push_back(dev);
                    } else {
                        continue;
                    }
                }

                // -- Show splash while starting --
                cv::Mat splash(WIN_H, WIN_W, CV_8UC3, COL_BG);
                drawTextCenter(splash, "Starting cameras...", WIN_H / 2, 1.0, COL_YELLOW);
                cv::imshow("AutoCalibration", splash);
                cv::waitKey(1);

                // ---- Phase 1: 启动所有 pipeline（不等帧）----
                auto initPipeline = [&cams](std::shared_ptr<ob::Device> dev) {
                    CamInstance cam;
                    cam.sn = dev->getDeviceInfo()->serialNumber();
                    cam.role = roleFromSn(cam.sn);
                    cam.dev = dev;
                    cam.pipe = std::make_shared<ob::Pipeline>(dev);
                    cam.paramsValid = false;
                    cam.streaming = false;
                    cam.depthScale = 0.001f;

                    try {
                        auto config = std::make_shared<ob::Config>();
                        try {
                            auto cp = cam.pipe->getStreamProfileList(OB_SENSOR_COLOR)
                                          ->getVideoStreamProfile(1920, 1080, OB_FORMAT_MJPG, 30);
                            if (cp) config->enableStream(cp);
                        } catch (...) {
                            std::cout << "  [WARN] " << cam.sn << " color 1920x1080@30 MJPG not available" << std::endl;
                        }
                        try {
                            auto dp = cam.pipe->getStreamProfileList(OB_SENSOR_DEPTH)
                                          ->getVideoStreamProfile(MULTI_CAM_CALIB_DEPTH_W, MULTI_CAM_CALIB_DEPTH_H, OB_FORMAT_Y16, 30);
                            if (dp) config->enableStream(dp);
                        } catch (...) {
                            std::cout << "  [WARN] " << cam.sn << " depth 512x512@30 Y16 not available" << std::endl;
                        }
                        config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ANY_SITUATION);
                        cam.pipe->disableFrameSync();
                        cam.pipe->start(config);
                        cam.streaming = true;
                        std::cout << "  " << cam.role << " (" << cam.sn << ") pipeline started." << std::endl;
                    }
                    catch (const ob::Error& e) {
                        std::cerr << "[ERROR] " << cam.sn << " start failed: " << e.getMessage() << std::endl;
                    }
                    cams.push_back(cam);
                };

                // FREE_RUN 模式：启动顺序无关
                for (auto& d : primaryDevs)   { initPipeline(d); Sleep(300); }
                for (auto& d : secondaryDevs) { initPipeline(d); Sleep(300); }

                // ---- Phase 2: 直接读内参（不逐台等帧，主循环会自然 poll）----
                std::cout << "  All pipelines started. Reading intrinsics..." << std::endl;
                Sleep(1000);

                for (size_t ci = 0; ci < cams.size(); ++ci) {
                    auto& cam = cams[ci];
                    if (!cam.streaming) continue;

                    OBCameraParam param;
                    bool paramOK = false;
                    // 用已知请求的分辨率直接读
                    try {
                        param = cam.pipe->getCameraParamWithProfile(1920, 1080, MULTI_CAM_CALIB_DEPTH_W, MULTI_CAM_CALIB_DEPTH_H);
                        if (param.rgbIntrinsic.fx > 1.0f) paramOK = true;
                    } catch (...) {}
                    if (!paramOK) {
                        try {
                            param = cam.pipe->getCameraParam();
                            if (param.rgbIntrinsic.fx > 1.0f) paramOK = true;
                        } catch (...) {}
                    }

                    if (paramOK) {
                        cam.colorK = buildIntrinsicMat(param.rgbIntrinsic);
                        cam.colorDist = buildDistCoeffs(param.rgbDistortion);
                        cam.d2c_R = cv::Mat(3, 3, CV_64F);
                        for (int r = 0; r < 3; r++)
                            for (int c = 0; c < 3; c++)
                                cam.d2c_R.at<double>(r, c) = (double)param.transform.rot[r * 3 + c];
                        cam.d2c_t = cv::Mat(3, 1, CV_64F);
                        cam.d2c_t.at<double>(0) = (double)param.transform.trans[0];
                        cam.d2c_t.at<double>(1) = (double)param.transform.trans[1];
                        cam.d2c_t.at<double>(2) = (double)param.transform.trans[2];
                        cam.paramsValid = true;
                        std::cout << "[OK] " << cam.role << " (" << cam.sn << ")"
                                  << "  color=" << param.rgbIntrinsic.width << "x" << param.rgbIntrinsic.height
                                  << "  fx=" << std::fixed << std::setprecision(1) << param.rgbIntrinsic.fx
                                  << "  fy=" << param.rgbIntrinsic.fy
                                  << "  D2C_t=[" << std::setprecision(2) << param.transform.trans[0]
                                  << "," << param.transform.trans[1] << "," << param.transform.trans[2] << "]mm" << std::endl;
                    } else {
                        std::cerr << "[WARN] " << cam.sn << " getCameraParam returned invalid data! Using defaults." << std::endl;
                        cam.colorK = (cv::Mat_<double>(3, 3) << 1000.0, 0, 960.0, 0, 1000.0, 540.0, 0, 0, 1);
                        cam.colorDist = cv::Mat::zeros(8, 1, CV_64F);
                        cam.paramsValid = true;
                        std::cout << "[OK] " << cam.role << " (" << cam.sn << ") using DEFAULT intrinsics (fx=1000)" << std::endl;
                    }
                }

                if (cams.empty()) {
                    statusMsg = "ERROR: No camera started!";
                    state = STATE_DETECTING;
                } else {
                    state = STATE_STREAMING;
                    std::cout << "\n>>> " << cams.size() << " cameras ready.\n" << std::endl;
                }
            }

            // Wait 2s between detection retries (but keep UI responsive)
            for (int w = 0; w < 20 && g_running && state == STATE_DETECTING; ++w) {
                cv::Mat screen = drawDetectionScreen(WIN_W, WIN_H, expectedSNs, foundSNs);
                cv::imshow("AutoCalibration", screen);
                if (cv::waitKey(100) == 27) { g_running = false; break; }
            }
            continue;
        }

        // ========== STATE: STREAMING / CAPTURING ==========
        if (state == STATE_STREAMING || state == STATE_CAPTURING) {
            // Poll frames
            for (size_t i = 0; i < cams.size(); ++i) {
                if (!cams[i].streaming) continue;
                auto fs = cams[i].pipe->waitForFrames(20);
                if (!fs) continue;
                auto color = fs->colorFrame();
                if (color && color->format() == OB_FORMAT_MJPG) {
                    cv::Mat raw(1, color->dataSize(), CV_8UC1, color->data());
                    cams[i].currentColor = cv::imdecode(raw, cv::IMREAD_COLOR);
                }
                auto depth = fs->depthFrame();
                if (depth)
                    cams[i].currentDepth = cv::Mat(depth->height(), depth->width(), CV_16UC1, depth->data()).clone();
            }

            // Detect chessboard + render panels
            int numCams = (int)cams.size();
            int panelW = WIN_W / std::max(1, numCams);
            int panelH = WIN_H - 90;  // leave space for status bar
            cv::Mat canvas(WIN_H, WIN_W, CV_8UC3, COL_BG);
            std::vector<bool> detected(numCams, false);
            std::vector<std::vector<cv::Point2f>> allCorners(numCams);
            std::vector<std::vector<int>> allCornerIds(numCams);

            // Locate TOP/LEFT/RIGHT indices and figure out which cams this stage needs
            int idxTop = -1, idxLeft = -1, idxRight = -1;
            for (int i = 0; i < numCams; ++i) {
                if (cams[i].sn == SN_TOP)   idxTop   = i;
                if (cams[i].sn == SN_LEFT)  idxLeft  = i;
                if (cams[i].sn == SN_RIGHT) idxRight = i;
            }
            std::vector<bool> needDetect(numCams, false);
            std::string stageLabel;
            if (currentStage == STAGE_LEFT_TOP) {
                if (idxTop  >= 0) needDetect[idxTop]  = true;
                if (idxLeft >= 0) needDetect[idxLeft] = true;
                stageLabel = "STAGE 1/4: LEFT <-> TOP";
            } else if (currentStage == STAGE_RIGHT_TOP) {
                if (idxTop   >= 0) needDetect[idxTop]   = true;
                if (idxRight >= 0) needDetect[idxRight] = true;
                stageLabel = "STAGE 2/4: RIGHT <-> TOP";
            } else if (currentStage == STAGE_LEFT_RIGHT) {
                if (idxLeft  >= 0) needDetect[idxLeft]  = true;
                if (idxRight >= 0) needDetect[idxRight] = true;
                stageLabel = "STAGE 3/5: LEFT <-> RIGHT";
            } else if (currentStage == STAGE_ALL_THREE) {
                if (idxTop   >= 0) needDetect[idxTop]   = true;
                if (idxLeft  >= 0) needDetect[idxLeft]  = true;
                if (idxRight >= 0) needDetect[idxRight] = true;
                stageLabel = "STAGE 4/5: ALL THREE (board visible to L+R+T)";
            } else if (currentStage == STAGE_WORLD) {
                if (idxTop >= 0) needDetect[idxTop] = true;
                stageLabel = "STAGE 5/5: WORLD ALIGNMENT (board on floor, +X -> archway)";
            } else {
                stageLabel = "ALL STAGES DONE - press C to compute";
            }

            for (int i = 0; i < numCams; ++i) {
                cv::Mat panel;
                if (!cams[i].currentColor.empty()) {
                    cv::resize(cams[i].currentColor, panel, cv::Size(panelW, panelH));
                    cv::Mat gray;
                    cv::cvtColor(cams[i].currentColor, gray, cv::COLOR_BGR2GRAY);
                    std::vector<cv::Point2f> charucoCorners;
                    std::vector<int> charucoIds;
                    std::vector<std::vector<cv::Point2f>> markerCorners;
                    std::vector<int> markerIds;
                    charucoDetector.detectBoard(gray, charucoCorners, charucoIds,
                                               markerCorners, markerIds);
                    if ((int)charucoCorners.size() >= 6) {
                        detected[i] = true;
                        allCorners[i] = charucoCorners;
                        allCornerIds[i] = charucoIds;
                        float sx = (float)panelW / cams[i].currentColor.cols;
                        float sy = (float)panelH / cams[i].currentColor.rows;
                        for (size_t j = 0; j < charucoCorners.size(); ++j) {
                            cv::Point pt((int)(charucoCorners[j].x * sx),
                                         (int)(charucoCorners[j].y * sy));
                            cv::circle(panel, pt, 5, cv::Scalar(0, 255, 0), 2);
                            cv::putText(panel, std::to_string(charucoIds[j]),
                                cv::Point(pt.x + 6, pt.y - 6),
                                cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(0, 255, 255), 1);
                        }

                        // STAGE_WORLD 专用：在 TOP 相机上用 solvePnP 算板姿 + 画 3D 坐标轴
                        if (currentStage == STAGE_WORLD && (int)i == idxTop && cams[i].paramsValid) {
                            std::vector<cv::Point3f> objPts;
                            std::vector<cv::Point2f> imgPts;
                            for (size_t k = 0; k < charucoIds.size(); ++k) {
                                int id = charucoIds[k];
                                if (id >= 0 && id < (int)boardCorners3D.size()) {
                                    objPts.push_back(boardCorners3D[id]);
                                    imgPts.push_back(charucoCorners[k]);
                                }
                            }
                            if (objPts.size() >= 6) {
                                cv::Mat rvec, tvec;
                                if (cv::solvePnP(objPts, imgPts, cams[i].colorK, cams[i].colorDist, rvec, tvec)) {
                                    // 把 rvec/tvec 保存为 4x4（TOP color 帧下的板姿，单位 mm）
                                    cv::Mat Rb; cv::Rodrigues(rvec, Rb);
                                    cv::Mat T_board_in_topcolor = cv::Mat::eye(4, 4, CV_64F);
                                    Rb.copyTo(T_board_in_topcolor(cv::Rect(0, 0, 3, 3)));
                                    T_board_in_topcolor.at<double>(0, 3) = tvec.at<double>(0);
                                    T_board_in_topcolor.at<double>(1, 3) = tvec.at<double>(1);
                                    T_board_in_topcolor.at<double>(2, 3) = tvec.at<double>(2);
                                    worldAlignPreview = T_board_in_topcolor.clone();
                                    worldPreviewValid = true;

                                    // 画 3D 轴：板原点 + 三个方向的轴端点（轴长 = 2 个方格 = 128mm）
                                    // 注：我们把世界系绕 X 翻 180° 以让 Z 朝上，所以：
                                    //   World +X = Board +X
                                    //   World +Y = Board -Y
                                    //   World +Z = Board -Z  （从板正面"冒出来"朝天空）
                                    float axLen = CHARUCO_SQUARE_LEN * 2.0f;
                                    std::vector<cv::Point3f> axisPts = {
                                        {0, 0, 0},            // 原点 O
                                        {axLen, 0, 0},        // +X (红)
                                        {0, -axLen, 0},       // +Y (绿) = Board -Y
                                        {0, 0, -axLen}        // +Z (蓝) = Board -Z（朝天空）
                                    };
                                    std::vector<cv::Point2f> axis2D;
                                    cv::projectPoints(axisPts, rvec, tvec, cams[i].colorK, cams[i].colorDist, axis2D);
                                    auto toPanel = [&](const cv::Point2f& p) {
                                        return cv::Point((int)(p.x * sx), (int)(p.y * sy));
                                    };
                                    cv::Point O  = toPanel(axis2D[0]);
                                    cv::Point Xp = toPanel(axis2D[1]);
                                    cv::Point Yp = toPanel(axis2D[2]);
                                    cv::Point Zp = toPanel(axis2D[3]);
                                    cv::arrowedLine(panel, O, Xp, cv::Scalar(0, 0, 255), 4, cv::LINE_AA, 0, 0.15);   // X 红
                                    cv::arrowedLine(panel, O, Yp, cv::Scalar(0, 255, 0), 4, cv::LINE_AA, 0, 0.15);   // Y 绿
                                    cv::arrowedLine(panel, O, Zp, cv::Scalar(255, 120, 0), 4, cv::LINE_AA, 0, 0.15); // Z 蓝
                                    cv::putText(panel, "+X", Xp + cv::Point(6, -6), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,0,255), 2);
                                    cv::putText(panel, "+Y", Yp + cv::Point(6, -6), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,0), 2);
                                    cv::putText(panel, "+Z", Zp + cv::Point(6, -6), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,120,0), 2);
                                }
                            }
                        }
                    } else if (currentStage == STAGE_WORLD && (int)i == idxTop) {
                        worldPreviewValid = false;
                    }
                } else {
                    panel = cv::Mat::zeros(panelH, panelW, CV_8UC3);
                }

                // 当前阶段不参与的相机：置暗
                bool active = needDetect[i];
                if (!active) panel *= 0.4;

                cv::Scalar labelCol = !active ? COL_GRAY
                                    : detected[i] ? COL_GREEN : COL_RED;
                std::string tag = active ? (detected[i] ? " [BOARD OK]" : " [no board]")
                                         : " (idle)";
                cv::putText(panel, cams[i].role + tag, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, labelCol, 2);

                // 当前阶段相机用彩色描边突出
                if (active) {
                    cv::rectangle(panel, cv::Rect(2, 2, panelW - 4, panelH - 4),
                        detected[i] ? COL_GREEN : COL_YELLOW, 3);
                }

                std::string paramStatus = cams[i].paramsValid ? "params OK" : "params FAIL";
                cv::putText(panel, paramStatus, cv::Point(10, 58),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cams[i].paramsValid ? COL_CYAN : COL_RED, 1);

                panel.copyTo(canvas(cv::Rect(i * panelW, 0, panelW, panelH)));

                if (i > 0)
                    cv::line(canvas, cv::Point(i * panelW, 0), cv::Point(i * panelW, panelH), COL_GRAY, 1);
            }

            // Status bar at bottom (stage-aware)
            cv::rectangle(canvas, cv::Rect(0, panelH, WIN_W, 90), COL_BANNER, cv::FILLED);

            // 当前阶段需要的相机是否都检测到了
            bool stageDetected = (currentStage != STAGE_READY);
            for (int i = 0; i < numCams; ++i)
                if (needDetect[i] && !detected[i]) stageDetected = false;

            int n0 = (int)captureStages[0].size();
            int n1 = (int)captureStages[1].size();
            int n2 = (int)captureStages[2].size();
            int n3 = (int)captureStages[3].size();

            // Stage 大标题
            drawTextCenter(canvas, stageLabel, panelH + 22, 0.75,
                currentStage == STAGE_READY ? COL_GREEN : COL_CYAN, 2);

            // 两个阶段各一个进度条
            auto drawStageBar = [&](int x, int y, const std::string& name, int cnt, bool isCur) {
                cv::Scalar bc = (cnt >= MIN_CAPTURES) ? COL_GREEN : (isCur ? COL_YELLOW : COL_GRAY);
                drawProgressBar(canvas, x, y, 240, 18, cnt, IDEAL_CAPTURES, bc);
                std::string t = name + ": " + std::to_string(cnt) + "/"
                              + std::to_string(IDEAL_CAPTURES) + (cnt >= MIN_CAPTURES ? " OK" : "");
                cv::putText(canvas, t, cv::Point(x + 245, y + 14),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, isCur ? COL_WHITE : COL_GRAY, 1);
            };
            drawStageBar(15,   panelH + 40, "1:L-T", n0, currentStage == STAGE_LEFT_TOP);
            drawStageBar(260,  panelH + 40, "2:R-T", n1, currentStage == STAGE_RIGHT_TOP);
            drawStageBar(505,  panelH + 40, "3:L-R", n2, currentStage == STAGE_LEFT_RIGHT);
            drawStageBar(750,  panelH + 40, "4:ALL", n3, currentStage == STAGE_ALL_THREE);
            {
                std::string ws = worldAlignValid ? "SET" : (currentStage == STAGE_WORLD ? "waiting..." : "not set");
                cv::Scalar wc = worldAlignValid ? COL_GREEN : (currentStage == STAGE_WORLD ? COL_YELLOW : COL_GRAY);
                cv::putText(canvas, "5:WRLD " + ws, cv::Point(995, panelH + 52),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, wc, 2);
            }

            // ---- 自动采集状态更新 ----
            bool autoCaptureNow = false;
            if (currentStage == STAGE_LEFT_TOP || currentStage == STAGE_RIGHT_TOP || currentStage == STAGE_LEFT_RIGHT || currentStage == STAGE_ALL_THREE) {
                if (stageDetected) { autoStableFrames++; }
                else               { autoStableFrames = 0; }
                if (autoCooldownFrames > 0) autoCooldownFrames--;
                if (autoFlashFrames   > 0) autoFlashFrames--;
                autoCaptureNow = (autoStableFrames >= AUTO_STABLE_MIN && autoCooldownFrames <= 0);
            } else {
                autoStableFrames   = 0;
                autoCooldownFrames = 0;
                autoFlashFrames    = 0;
            }

            // 操作指引
            std::string instr;
            if (currentStage == STAGE_LEFT_TOP || currentStage == STAGE_RIGHT_TOP || currentStage == STAGE_LEFT_RIGHT || currentStage == STAGE_ALL_THREE) {
                if (stageDetected) {
                    instr = autoCooldownFrames > 0
                        ? "Auto: cooling... " + std::to_string(autoCooldownFrames / 30 + 1) + "s  "
                        : "Auto: capturing...  ";
                } else {
                    instr = "Place board in highlighted views  ";
                }
                int curN = (currentStage == STAGE_LEFT_TOP) ? n0 : (currentStage == STAGE_RIGHT_TOP) ? n1 : (currentStage == STAGE_LEFT_RIGHT) ? n2 : n3;
                if (curN >= MIN_CAPTURES) instr += "[N] Next stage  ";
            } else if (currentStage == STAGE_WORLD) {
                if (worldPreviewValid) {
                    instr = "[SPACE] Accept world frame  ";
                } else {
                    instr = "Place board FLAT on floor, +X -> archway  ";
                }
                instr += "[N] Skip (no align)  ";
            }
            if (n0 >= MIN_CAPTURES && n1 >= MIN_CAPTURES && n2 >= MIN_CAPTURES && n3 >= MIN_CAPTURES && currentStage == STAGE_READY)
                instr += "[C] Compute & Save  ";
            instr += "[R] Reset  [ESC] Exit";
            cv::putText(canvas, instr, cv::Point(20, panelH + 78),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, COL_GRAY, 1);

            // 状态消息
            if (!statusMsg.empty())
                drawTextCenter(canvas, statusMsg, panelH - 30, 0.8, COL_YELLOW, 2);

            // 自动采集闪光效果
            if (autoFlashFrames > 0 && (currentStage == STAGE_LEFT_TOP || currentStage == STAGE_RIGHT_TOP || currentStage == STAGE_LEFT_RIGHT || currentStage == STAGE_ALL_THREE)) {
                double alpha = (double)autoFlashFrames / AUTO_FLASH_MAX * 0.35;
                cv::Mat flashOverlay;
                canvas.copyTo(flashOverlay);
                flashOverlay.setTo(cv::Scalar(0, 150, 0));  // 绿色闪光
                cv::addWeighted(flashOverlay, alpha, canvas, 1.0 - alpha, 0, canvas);
            }

            cv::imshow("AutoCalibration", canvas);
            int key = cv::waitKey(30);
            if (key == 27) break;

            // ---- R: 重置当前阶段（在 READY 态则全清） ----
            if (key == 'r' || key == 'R') {
                if (currentStage == STAGE_READY) {
                    captureStages[0].clear();
                    captureStages[1].clear();
                    captureStages[2].clear();
                    captureStages[3].clear();
                    worldAlignValid = false;
                    worldAlign = cv::Mat();
                    currentStage = STAGE_LEFT_TOP;
                    statusMsg = "All stages reset.";
                } else if (currentStage == STAGE_WORLD) {
                    worldAlignValid = false;
                    worldAlign = cv::Mat();
                    statusMsg = "World alignment cleared.";
                } else {
                    captureStages[currentStage].clear();
                    statusMsg = std::string("Stage ")
                              + (currentStage == STAGE_LEFT_TOP ? "LEFT-TOP" : currentStage == STAGE_RIGHT_TOP ? "RIGHT-TOP" : currentStage == STAGE_LEFT_RIGHT ? "LEFT-RIGHT" : "ALL-THREE") + " reset.";
                }
                std::cout << "[Reset] " << statusMsg << std::endl;
            }

            // ---- N: 进入下一阶段 ----
            if ((key == 'n' || key == 'N') && currentStage != STAGE_READY) {
                if (currentStage == STAGE_LEFT_TOP) {
                    if (n0 < MIN_CAPTURES) {
                        statusMsg = "Need at least " + std::to_string(MIN_CAPTURES) + " captures this stage!";
                    } else {
                        currentStage = STAGE_RIGHT_TOP;
                        statusMsg = "--> Stage 2: RIGHT <-> TOP. Move board into RIGHT+TOP overlap.";
                        std::cout << "\n========== Stage 2: RIGHT <-> TOP ==========\n" << std::endl;
                    }
                } else if (currentStage == STAGE_RIGHT_TOP) {
                    if (n1 < MIN_CAPTURES) {
                        statusMsg = "Need at least " + std::to_string(MIN_CAPTURES) + " captures this stage!";
                    } else {
                        currentStage = STAGE_LEFT_RIGHT;
                        statusMsg = "--> Stage 3: LEFT <-> RIGHT. Move board into LEFT+RIGHT overlap.";
                        std::cout << "\n========== Stage 3: LEFT <-> RIGHT ==========\n" << std::endl;
                    }
                } else if (currentStage == STAGE_LEFT_RIGHT) {
                    if (n2 < MIN_CAPTURES) {
                        statusMsg = "Need at least " + std::to_string(MIN_CAPTURES) + " captures this stage!";
                    } else {
                        currentStage = STAGE_ALL_THREE;
                        statusMsg = "--> Stage 4: ALL THREE. Board must be visible to L+R+T simultaneously.";
                        std::cout << "\n========== Stage 4: ALL THREE ==========\n" << std::endl;
                    }
                } else if (currentStage == STAGE_ALL_THREE) {
                    if (n3 < MIN_CAPTURES) {
                        statusMsg = "Need at least " + std::to_string(MIN_CAPTURES) + " captures this stage!";
                    } else {
                        currentStage = STAGE_WORLD;
                        statusMsg = "--> Stage 5: Place ChArUco FLAT on floor, +X toward archway.";
                        std::cout << "\n========== Stage 5: WORLD ALIGNMENT ==========\n" << std::endl;
                    }
                } else if (currentStage == STAGE_WORLD) {
                    worldAlignValid = false;
                    worldAlign = cv::Mat();
                    currentStage = STAGE_READY;
                    statusMsg = "Skipped world align. Press C to compute.";
                    std::cout << "\n[Stage 5 skipped. Press C.]\n" << std::endl;
                }
            }

            // ---- SPACE (STAGE_WORLD): 接受当前板姿作为世界系 ----
            if (key == ' ' && currentStage == STAGE_WORLD && worldPreviewValid && idxTop >= 0) {
                // worldAlignPreview = T_board_in_TOPcolor (4x4, trans in mm)
                cv::Mat T_bc = worldAlignPreview;  // board -> TOP color
                cv::Mat R_bc = T_bc(cv::Rect(0, 0, 3, 3));
                cv::Mat t_bc = T_bc(cv::Rect(3, 0, 1, 3));
                // inverse: TOP color -> board (= world)
                cv::Mat R_cb = R_bc.t();
                cv::Mat t_cb = -R_cb * t_bc;

                // 再从 TOP color -> TOP depth （因为 T_world_depth 基于 depth 坐标系）
                // p_color = R_d2c * p_depth + t_d2c
                // p_board = R_cb * p_color + t_cb
                //        = R_cb * R_d2c * p_depth + R_cb * t_d2c + t_cb
                cv::Mat R_d2c = cams[idxTop].d2c_R.empty() ? cv::Mat::eye(3, 3, CV_64F) : cams[idxTop].d2c_R;
                cv::Mat t_d2c = cams[idxTop].d2c_t.empty() ? cv::Mat::zeros(3, 1, CV_64F) : cams[idxTop].d2c_t;
                cv::Mat R_align = R_cb * R_d2c;
                cv::Mat t_align = R_cb * t_d2c + t_cb;  // 单位 mm

                worldAlign = cv::Mat::eye(4, 4, CV_64F);
                R_align.copyTo(worldAlign(cv::Rect(0, 0, 3, 3)));
                worldAlign.at<double>(0, 3) = t_align.at<double>(0) / 1000.0;  // mm -> m
                worldAlign.at<double>(1, 3) = t_align.at<double>(1) / 1000.0;
                worldAlign.at<double>(2, 3) = t_align.at<double>(2) / 1000.0;

                // Build proper world frame from board pose:
                //   Board normal → world +Z (flip if pointing down)
                //   Board X → world +X (orthogonalized to Z)
                //   World Y = cross(Z, X) for right-handed system
                cv::Mat R_align_3x3 = worldAlign(cv::Rect(0, 0, 3, 3));
                // Rows of R_align_3x3 = board axes in TOP depth coords
                cv::Vec3d bx_raw(R_align_3x3.at<double>(0,0), R_align_3x3.at<double>(0,1), R_align_3x3.at<double>(0,2));
                cv::Vec3d bz_raw(R_align_3x3.at<double>(2,0), R_align_3x3.at<double>(2,1), R_align_3x3.at<double>(2,2));
                double nz = cv::norm(bz_raw);
                if (nz < 1e-9) { std::cerr << "[World align] ERROR: zero normal!" << std::endl; continue; }
                bz_raw /= nz;
                // Board normal points away from printed side (into floor if printed-side-up).
                // We want world +Z pointing UP, so flip if bz_raw has negative Z in depth frame.
                cv::Vec3d bz = (bz_raw[2] < 0) ? bz_raw : -bz_raw;
                // Make X orthogonal to Z, keeping it as close to board X as possible
                cv::Vec3d by = bz.cross(bx_raw);
                double ny = cv::norm(by);
                if (ny < 1e-9) { std::cerr << "[World align] ERROR: degenerate X-Z!" << std::endl; continue; }
                by /= ny;
                cv::Vec3d bx = by.cross(bz);  // ensures right-handed: Z × X = Y
                // Build new rotation matrix: rows = bx, by, bz in depth coords
                cv::Mat R_new = cv::Mat::eye(3, 3, CV_64F);
                for (int k = 0; k < 3; ++k) {
                    R_new.at<double>(0, k) = bx[k];  // row 0 = bx
                    R_new.at<double>(1, k) = by[k];  // row 1 = by
                    R_new.at<double>(2, k) = bz[k];  // row 2 = bz
                }
                R_new.copyTo(worldAlign(cv::Rect(0, 0, 3, 3)));
                // Rotate translation into new world frame too
                cv::Vec3d t_old(worldAlign.at<double>(0,3), worldAlign.at<double>(1,3), worldAlign.at<double>(2,3));
                cv::Vec3d t_new;
                t_new[0] = R_new.at<double>(0,0)*t_old[0] + R_new.at<double>(0,1)*t_old[1] + R_new.at<double>(0,2)*t_old[2];
                t_new[1] = R_new.at<double>(1,0)*t_old[0] + R_new.at<double>(1,1)*t_old[1] + R_new.at<double>(1,2)*t_old[2];
                t_new[2] = R_new.at<double>(2,0)*t_old[0] + R_new.at<double>(2,1)*t_old[1] + R_new.at<double>(2,2)*t_old[2];
                worldAlign.at<double>(0,3) = t_new[0];
                worldAlign.at<double>(1,3) = t_new[1];
                worldAlign.at<double>(2,3) = t_new[2];

                worldAlignValid = true;
                currentStage = STAGE_READY;
                statusMsg = "World align SET. Press C to compute.";
                std::cout << "\n[World align] accepted. T_align (TOP depth -> world):\n";
                for (int r = 0; r < 4; ++r) {
                    std::cout << "  ";
                    for (int c = 0; c < 4; ++c)
                        std::cout << std::fixed << std::setprecision(6) << std::setw(11)
                                  << worldAlign.at<double>(r, c) << " ";
                    std::cout << "\n";
                }
                std::cout << "[Now press C.]\n" << std::endl;
                continue;  // 跳过下面的 capture 采集逻辑
            }

            // ---- SPACE / Auto: 采集当前阶段一组样本（Stage1 / Stage2）----
            if ((key == ' ' || autoCaptureNow) && stageDetected && (currentStage == STAGE_LEFT_TOP || currentStage == STAGE_RIGHT_TOP || currentStage == STAGE_LEFT_RIGHT || currentStage == STAGE_ALL_THREE)) {
                CalibCapture capture;
                capture.minQualityScore = 999.0;
                capture.maxReprojErrPx = 0.0;
                bool ok = true;
                for (int i = 0; i < numCams; ++i) {
                    CamPose pose;
                    pose.sn = cams[i].sn;
                    pose.cornerCount = 0;
                    pose.reprojErrPx = 999.0;
                    pose.edgeMarginPx = 0.0;
                    pose.boardAreaRatio = 0.0;
                    pose.qualityScore = 0.0;
                    pose.qualityOK = false;
                    pose.valid = false;
                    if (!needDetect[i]) {
                        // 非当前阶段相机：占位空 pose
                        capture.poses.push_back(pose);
                        continue;
                    }
                    if (!detected[i] || !cams[i].paramsValid || allCorners[i].empty()) {
                        ok = false;
                        capture.poses.push_back(pose);
                        continue;
                    }
                    pose.corners = allCorners[i];
                    pose.cornerIds = allCornerIds[i];
                    evaluatePoseQuality(cams[i], pose, boardCorners3D);
                    pose.valid = pose.qualityOK;
                    capture.minQualityScore = std::min(capture.minQualityScore, pose.qualityScore);
                    capture.maxReprojErrPx = std::max(capture.maxReprojErrPx, pose.reprojErrPx);
                    std::cout << "  [Quality] " << cams[i].role
                              << " corners=" << pose.cornerCount
                              << " reproj=" << std::fixed << std::setprecision(2) << pose.reprojErrPx << "px"
                              << " margin=" << std::setprecision(0) << pose.edgeMarginPx << "px"
                              << " area=" << std::setprecision(3) << pose.boardAreaRatio
                              << " score=" << std::setprecision(1) << pose.qualityScore
                              << (pose.qualityOK ? " PASS" : " REJECT") << std::endl;
                    if (!pose.qualityOK) {
                        ok = false;
                        statusMsg = "Low quality sample: " + cams[i].role
                                  + " corners=" + std::to_string(pose.cornerCount)
                                  + " reproj=" + std::to_string(pose.reprojErrPx).substr(0, 4) + "px";
                    }
                    capture.poses.push_back(pose);
                }

                auto& curList = captureStages[currentStage];

                // 与上一张对比，标定板必须移动足够
                if (ok && !curList.empty()) {
                    double maxShift = 0;
                    for (int i = 0; i < numCams; ++i) {
                        if (!needDetect[i]) continue;
                        if (!capture.poses[i].valid || !curList.back().poses[i].valid) continue;
                        const auto& cur = capture.poses[i].corners;
                        const auto& prev = curList.back().poses[i].corners;
                        if (cur.size() != prev.size()) { maxShift = 999.0; continue; }
                        double sumDist = 0;
                        for (size_t j = 0; j < cur.size(); ++j) {
                            double dx = cur[j].x - prev[j].x;
                            double dy = cur[j].y - prev[j].y;
                            sumDist += std::sqrt(dx*dx + dy*dy);
                        }
                        double avg = sumDist / cur.size();
                        if (avg > maxShift) maxShift = avg;
                    }
                    if (maxShift < 30.0) {
                        statusMsg = "Board didn't move enough! Move it first.";
                        std::cout << "[REJECTED] shift=" << std::fixed << std::setprecision(1)
                                  << maxShift << "px (need >30px)" << std::endl;
                        ok = false;
                        if (autoCaptureNow) autoCooldownFrames = 30;  // 1s 后重试
                    } else {
                        std::cout << "[OK] shift=" << std::fixed << std::setprecision(1) << maxShift << "px" << std::endl;
                    }
                }

                if (ok) {
                    curList.push_back(capture);
                    int n = (int)curList.size();
                    statusMsg = std::string("Stage ")
                              + (currentStage == STAGE_LEFT_TOP ? "LEFT-TOP" : currentStage == STAGE_RIGHT_TOP ? "RIGHT-TOP" : currentStage == STAGE_LEFT_RIGHT ? "LEFT-RIGHT" : "ALL-THREE")
                              + " #" + std::to_string(n)
                              + "  Qmin=" + std::to_string((int)capture.minQualityScore)
                              + "  reprojMax=" + std::to_string(capture.maxReprojErrPx).substr(0, 4) + "px";
                    std::cout << "[Capture stage="
                              << (currentStage == STAGE_LEFT_TOP ? "LEFT-TOP" : currentStage == STAGE_RIGHT_TOP ? "RIGHT-TOP" : currentStage == STAGE_LEFT_RIGHT ? "LEFT-RIGHT" : "ALL-THREE")
                              << " #" << n << "] OK"
                              << " Qmin=" << std::fixed << std::setprecision(1) << capture.minQualityScore
                              << " reprojMax=" << std::setprecision(2) << capture.maxReprojErrPx << "px"
                              << std::endl;
                    state = STATE_CAPTURING;
                    if (autoCaptureNow) {
                        autoCooldownFrames = AUTO_COOLDOWN_MAX;
                        autoFlashFrames = AUTO_FLASH_MAX;
                    }
                    // Auto-advance to next stage when IDEAL_CAPTURES reached
                    if (n >= IDEAL_CAPTURES && currentStage != STAGE_WORLD && currentStage != STAGE_READY) {
                        int nextStage = (int)currentStage + 1;
                        if (nextStage <= STAGE_ALL_THREE) {
                            currentStage = (CalibStage)nextStage;
                            autoStableFrames = 0;
                            autoCooldownFrames = 0;
                            const char* names[] = {"LEFT-TOP","RIGHT-TOP","LEFT-RIGHT","ALL-THREE","WORLD"};
                            std::cout << "\n>>> [Auto-advance] Stage " << names[currentStage]
                                      << " (" << n << "/" << IDEAL_CAPTURES << " done)\n" << std::endl;
                        }
                    }
                }
            }

            // ---- C: 计算并保存 ----
            if ((key == 'c' || key == 'C') && n0 >= MIN_CAPTURES && n1 >= MIN_CAPTURES && n2 >= MIN_CAPTURES && n3 >= MIN_CAPTURES) {
                std::cout << "\n========== COMPUTE (staged, TOP bridge) ==========" << std::endl;
                std::cout << "stage0=" << n0 << " stage1=" << n1 << " stage2=" << n2 << " stage3=" << n3 << std::endl;

                if (idxTop < 0 || idxLeft < 0 || idxRight < 0) {
                    std::cerr << "[ERROR] Camera indices not resolved: TOP=" << idxTop
                              << " LEFT=" << idxLeft << " RIGHT=" << idxRight << std::endl;
                    statusMsg = "ERROR: camera indices missing";
                    continue;
                }

                calibResults.clear();

                auto computeSlaveVsTop = [&](int ci, int mIdx, const std::vector<CalibCapture>& caps) -> CalibResult {
                    std::cout << "\n--- " << cams[ci].role << " (" << cams[ci].sn << ") ---" << std::endl;

                    std::vector<std::vector<cv::Point3f>> allObj;
                    std::vector<std::vector<cv::Point2f>> slavePts, masterPts;

                    for (size_t fi = 0; fi < caps.size(); ++fi) {
                        if ((int)caps[fi].poses.size() <= std::max(mIdx, ci)) continue;
                        const CamPose& mp = caps[fi].poses[mIdx];
                        const CamPose& sp = caps[fi].poses[ci];
                        if (!mp.valid || !sp.valid) continue;
                        if (mp.corners.empty() || sp.corners.empty()) continue;
                        // 按 corner ID 匹配 slave 和 master 的共同角点
                        std::vector<cv::Point3f> frameObj;
                        std::vector<cv::Point2f> frameSlave, frameMaster;
                        for (size_t si = 0; si < sp.cornerIds.size(); ++si) {
                            int sid = sp.cornerIds[si];
                            for (size_t mi = 0; mi < mp.cornerIds.size(); ++mi) {
                                if (mp.cornerIds[mi] == sid) {
                                    frameObj.push_back(boardCorners3D[sid]);
                                    frameSlave.push_back(sp.corners[si]);
                                    frameMaster.push_back(mp.corners[mi]);
                                    break;
                                }
                            }
                        }
                        if ((int)frameObj.size() < 6) continue;
                        allObj.push_back(frameObj);
                        slavePts.push_back(frameSlave);
                        masterPts.push_back(frameMaster);
                    }

                    std::cout << "  Valid point sets: " << slavePts.size() << std::endl;

                    CalibResult res;
                    res.sn = cams[ci].sn;
                    res.T_world_depth = cv::Mat::eye(4, 4, CV_64F);
                    res.rmsError = 999.0;
                    res.quality = "FAILED";

                    if (slavePts.size() < 3) {
                        std::cerr << "  [ERROR] Not enough valid pairs (<3)!" << std::endl;
                        return res;
                    }

                    // ChArUco combined with D2C inverse for SVD rigid alignment
                    cv::Mat Rd2c_s_inv = cams[ci].d2c_R.empty() ? cv::Mat::eye(3,3,CV_64F) : cams[ci].d2c_R.t();
                    cv::Mat td2c_s = cams[ci].d2c_t.empty() ? cv::Mat::zeros(3,1,CV_64F) : cams[ci].d2c_t;
                    cv::Mat Rd2c_m_inv = cams[mIdx].d2c_R.empty() ? cv::Mat::eye(3,3,CV_64F) : cams[mIdx].d2c_R.t();
                    cv::Mat td2c_m = cams[mIdx].d2c_t.empty() ? cv::Mat::zeros(3,1,CV_64F) : cams[mIdx].d2c_t;

                    struct Frame3DSet {
                        std::vector<cv::Point3d> slave;
                        std::vector<cv::Point3d> master;
                        double reprojErr;
                        double residualMm;
                        size_t index;
                    };
                    std::vector<Frame3DSet> frameSets;
                    int goodCaptures = 0;
                    for (size_t fi = 0; fi < slavePts.size(); ++fi) {
                        cv::Mat rvec_s, tvec_s, rvec_m, tvec_m;
                        bool ok_s = cv::solvePnP(allObj[fi], slavePts[fi], cams[ci].colorK, cams[ci].colorDist, rvec_s, tvec_s);
                        bool ok_m = cv::solvePnP(allObj[fi], masterPts[fi], cams[mIdx].colorK, cams[mIdx].colorDist, rvec_m, tvec_m);
                        if (!ok_s || !ok_m) continue;
                        if (tvec_s.at<double>(2) < 100.0 || tvec_m.at<double>(2) < 100.0) continue;

                        std::vector<cv::Point2f> reproj_s, reproj_m;
                        cv::projectPoints(allObj[fi], rvec_s, tvec_s, cams[ci].colorK, cams[ci].colorDist, reproj_s);
                        cv::projectPoints(allObj[fi], rvec_m, tvec_m, cams[mIdx].colorK, cams[mIdx].colorDist, reproj_m);
                        double err_s = 0, err_m = 0;
                        for (int j = 0; j < (int)allObj[fi].size(); ++j) {
                            double dxs = reproj_s[j].x - slavePts[fi][j].x, dys = reproj_s[j].y - slavePts[fi][j].y;
                            double dxm = reproj_m[j].x - masterPts[fi][j].x, dym = reproj_m[j].y - masterPts[fi][j].y;
                            err_s += std::sqrt(dxs*dxs + dys*dys);
                            err_m += std::sqrt(dxm*dxm + dym*dym);
                        }
                        err_s /= allObj[fi].size();
                        err_m /= allObj[fi].size();
                        if (err_s > COMPUTE_MAX_REPROJ_ERR_PX || err_m > COMPUTE_MAX_REPROJ_ERR_PX) {
                            std::cout << "  [Reject PnP] frame=" << fi
                                      << " slave=" << std::fixed << std::setprecision(2) << err_s
                                      << "px master=" << err_m << "px" << std::endl;
                            continue;
                        }

                        cv::Mat R_s, R_m;
                        cv::Rodrigues(rvec_s, R_s);
                        cv::Rodrigues(rvec_m, R_m);
                        Frame3DSet fs;
                        fs.reprojErr = std::max(err_s, err_m);
                        fs.residualMm = 999.0;
                        fs.index = fi;
                        for (int j = 0; j < (int)allObj[fi].size(); ++j) {
                            cv::Mat p_obj = (cv::Mat_<double>(3,1) <<
                                (double)allObj[fi][j].x, (double)allObj[fi][j].y, (double)allObj[fi][j].z);
                            cv::Mat p_s_color = R_s * p_obj + tvec_s;
                            cv::Mat p_s_depth = Rd2c_s_inv * (p_s_color - td2c_s);
                            cv::Mat p_m_color = R_m * p_obj + tvec_m;
                            cv::Mat p_m_depth = Rd2c_m_inv * (p_m_color - td2c_m);
                            fs.slave.push_back(cv::Point3d(p_s_depth.at<double>(0), p_s_depth.at<double>(1), p_s_depth.at<double>(2)));
                            fs.master.push_back(cv::Point3d(p_m_depth.at<double>(0), p_m_depth.at<double>(1), p_m_depth.at<double>(2)));
                        }
                        frameSets.push_back(fs);
                        goodCaptures++;
                    }

                    std::vector<cv::Point3d> allSlavePts3D, allMasterPts3D;
                    for (const auto& fs : frameSets) {
                        allSlavePts3D.insert(allSlavePts3D.end(), fs.slave.begin(), fs.slave.end());
                        allMasterPts3D.insert(allMasterPts3D.end(), fs.master.begin(), fs.master.end());
                    }
                    std::cout << "  Good captures: " << goodCaptures << "/" << slavePts.size()
                              << "  3D pairs: " << allMasterPts3D.size() << std::endl;

                    if (goodCaptures < 3) {
                        std::cerr << "  [ERROR] Not enough good solvePnP!" << std::endl;
                        return res;
                    }

                    cv::Mat R_svd, t_svd;
                    if (!solveRigidSVD(allSlavePts3D, allMasterPts3D, R_svd, t_svd)) {
                        std::cerr << "  [ERROR] SVD failed!" << std::endl;
                        return res;
                    }

                    std::vector<double> frameResiduals;
                    for (auto& fs : frameSets) {
                        double err = 0.0;
                        for (size_t j = 0; j < fs.slave.size(); ++j) {
                            cv::Mat ps = (cv::Mat_<double>(3,1) << fs.slave[j].x, fs.slave[j].y, fs.slave[j].z);
                            cv::Mat pm = (cv::Mat_<double>(3,1) << fs.master[j].x, fs.master[j].y, fs.master[j].z);
                            cv::Mat diff = pm - (R_svd * ps + t_svd);
                            err += diff.dot(diff);
                        }
                        fs.residualMm = fs.slave.empty() ? 999.0 : std::sqrt(err / fs.slave.size());
                        frameResiduals.push_back(fs.residualMm);
                    }

                    std::sort(frameResiduals.begin(), frameResiduals.end());
                    double medianResidual = frameResiduals.empty() ? 999.0 : frameResiduals[frameResiduals.size() / 2];
                    double residualThresh = std::max(8.0, medianResidual * 2.5);

                    std::vector<cv::Point3d> inlierSlavePts3D, inlierMasterPts3D;
                    int inlierFrames = 0;
                    for (const auto& fs : frameSets) {
                        if (fs.residualMm <= residualThresh) {
                            inlierFrames++;
                            inlierSlavePts3D.insert(inlierSlavePts3D.end(), fs.slave.begin(), fs.slave.end());
                            inlierMasterPts3D.insert(inlierMasterPts3D.end(), fs.master.begin(), fs.master.end());
                        } else {
                            std::cout << "  [Reject 3D] frame=" << fs.index
                                      << " residual=" << std::fixed << std::setprecision(2)
                                      << fs.residualMm << "mm > " << residualThresh << "mm" << std::endl;
                        }
                    }

                    if (inlierFrames >= COMPUTE_MIN_INLIER_FRAMES &&
                        inlierSlavePts3D.size() >= 6 &&
                        inlierSlavePts3D.size() < allSlavePts3D.size()) {
                        std::cout << "  Robust inliers: " << inlierFrames << "/" << frameSets.size()
                                  << " frames, " << inlierSlavePts3D.size() << "/" << allSlavePts3D.size()
                                  << " points" << std::endl;
                        allSlavePts3D.swap(inlierSlavePts3D);
                        allMasterPts3D.swap(inlierMasterPts3D);
                        solveRigidSVD(allSlavePts3D, allMasterPts3D, R_svd, t_svd);
                    } else {
                        std::cout << "  Robust inliers: using all frames (median residual="
                                  << std::fixed << std::setprecision(2) << medianResidual << "mm)" << std::endl;
                    }

                    int Npts = (int)allMasterPts3D.size();
                    double totalErr = 0;
                    for (int j = 0; j < Npts; ++j) {
                        cv::Mat ps = (cv::Mat_<double>(3,1) << allSlavePts3D[j].x, allSlavePts3D[j].y, allSlavePts3D[j].z);
                        cv::Mat pm = (cv::Mat_<double>(3,1) << allMasterPts3D[j].x, allMasterPts3D[j].y, allMasterPts3D[j].z);
                        cv::Mat diff = pm - (R_svd * ps + t_svd);
                        totalErr += diff.dot(diff);
                    }
                    double rmse_mm = std::sqrt(totalErr / Npts);

                    std::cout << "  RMSE=" << std::setprecision(2) << rmse_mm << "mm"
                              << "  dist=" << cv::norm(t_svd) << "mm"
                              << "  T=[" << t_svd.at<double>(0) << "," << t_svd.at<double>(1) << "," << t_svd.at<double>(2) << "]mm" << std::endl;

                    cv::Mat transform = cv::Mat::eye(4,4,CV_64F);
                    R_svd.copyTo(transform(cv::Rect(0,0,3,3)));
                    transform.at<double>(0,3) = t_svd.at<double>(0) / 1000.0;
                    transform.at<double>(1,3) = t_svd.at<double>(1) / 1000.0;
                    transform.at<double>(2,3) = t_svd.at<double>(2) / 1000.0;

                    res.T_world_depth = transform;
                    res.rmsError = rmse_mm;
                    res.quality = (rmse_mm < 5.0) ? "EXCELLENT"
                                : (rmse_mm < 15.0) ? "GOOD"
                                : (rmse_mm < 30.0) ? "OK" : "POOR";
                    std::cout << "  Quality: " << res.quality << std::endl;
                    return res;
                };

                // Three pairwise SVD calibrations
                CalibResult resLT = computeSlaveVsTop(idxLeft,  idxTop,  captureStages[0]);  // LEFT → TOP
                CalibResult resRT = computeSlaveVsTop(idxRight, idxTop,  captureStages[1]);  // RIGHT → TOP
                CalibResult resLR = captureStages[2].size() >= 3
                    ? computeSlaveVsTop(idxLeft, idxRight, captureStages[2])  // LEFT → RIGHT
                    : CalibResult();

                // Three-camera captures: all pairs from same frames
                CalibResult resLT3, resRT3, resLR3;
                bool haveAll = captureStages[3].size() >= 3;
                if (haveAll) {
                    resLT3 = computeSlaveVsTop(idxLeft,  idxTop,   captureStages[3]);  // LEFT→TOP
                    resRT3 = computeSlaveVsTop(idxRight, idxTop,   captureStages[3]);  // RIGHT→TOP
                    resLR3 = computeSlaveVsTop(idxLeft,  idxRight, captureStages[3]);  // LEFT→RIGHT
                }

                // Average all available estimates
                bool haveLR = !resLR.T_world_depth.empty();
                if (haveLR || haveAll) {
                    std::vector<cv::Mat> transformsLT = {resLT.T_world_depth};
                    std::vector<cv::Mat> transformsRT = {resRT.T_world_depth};

                    // From LEFT-RIGHT pair: T_LT = T_RT * T_LR, T_RT = T_LT * inv(T_LR)
                    if (haveLR) {
                        transformsLT.push_back(resRT.T_world_depth * resLR.T_world_depth);
                        transformsRT.push_back(resLT.T_world_depth * invertRigidTransform44(resLR.T_world_depth));
                    }
                    // From three-camera captures
                    if (haveAll) {
                        transformsLT.push_back(resLT3.T_world_depth);
                        transformsRT.push_back(resRT3.T_world_depth);
                        transformsLT.push_back(resRT3.T_world_depth * resLR3.T_world_depth);
                        transformsRT.push_back(resLT3.T_world_depth * invertRigidTransform44(resLR3.T_world_depth));
                    }

                    resLT.T_world_depth = averageTransforms(transformsLT);
                    resRT.T_world_depth = averageTransforms(transformsRT);
                    resLT.quality = "AVG(" + std::to_string(transformsLT.size()) + " est.)";
                    resRT.quality = "AVG(" + std::to_string(transformsRT.size()) + " est.)";

                    std::cout << "\n--- Averaged " << transformsLT.size() << " estimates per camera ---\n" << std::endl;
                }

                // Add TOP as identity
                {
                    CalibResult resTop;
                    resTop.sn = cams[idxTop].sn;
                    resTop.T_world_depth = cv::Mat::eye(4, 4, CV_64F);
                    resTop.rmsError = 0.0;
                    resTop.quality = "REFERENCE (TOP)";
                    calibResults.push_back(resTop);
                }
                calibResults.push_back(resLT);
                calibResults.push_back(resRT);

                // Bake world alignment into all matrices (no separate [align] block)
                if (worldAlignValid) {
                    std::cout << "\nBaking world alignment into all matrices...\n";
                    for (auto& r : calibResults) {
                        r.T_world_depth = worldAlign * r.T_world_depth;
                    }
                }

                std::cout << "\nTotal results: " << calibResults.size() << std::endl;
                std::cout << "World align: " << (worldAlignValid ? "YES (baked in)" : "NO (identity)") << std::endl;
                if (!calibResults.empty() && saveTransformsToFile(OUTPUT_FILE, calibResults)) {
                    std::cout << "============================================\n"
                              << "  SAVED to: " << OUTPUT_FILE << "\n"
                              << "============================================\n" << std::endl;
                    state = STATE_DONE;
                } else {
                    statusMsg = "ERROR: Failed to save file!";
                }
            }
            continue;
        }

        // ========== STATE: DONE ==========
        if (state == STATE_DONE) {
            cv::Mat screen(WIN_H, WIN_W, CV_8UC3, COL_BG);
            drawTextCenter(screen, "Calibration Complete!", 80, 1.3, COL_GREEN, 3);

            int y = 160;
            for (size_t i = 0; i < calibResults.size(); ++i) {
                const CalibResult& r = calibResults[i];
                std::string role = roleFromSn(r.sn);
                cv::Scalar col = (r.rmsError < 1.0) ? COL_GREEN : (r.rmsError < 2.0) ? COL_YELLOW : COL_RED;

                std::stringstream ss;
                ss << role << " (" << r.sn << ")   RMS = "
                   << std::fixed << std::setprecision(3) << r.rmsError << " mm   [" << r.quality << "]";
                cv::putText(screen, ss.str(), cv::Point(WIN_W / 2 - 350, y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, col, 2);

                // Translation info
                const cv::Mat& T = r.T_world_depth;
                std::stringstream ts;
                ts << "    t = (" << std::fixed << std::setprecision(3)
                   << T.at<double>(0, 3) << ", " << T.at<double>(1, 3) << ", " << T.at<double>(2, 3) << ") m";
                cv::putText(screen, ts.str(), cv::Point(WIN_W / 2 - 350, y + 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, COL_GRAY, 1);
                y += 80;
            }

            drawTextCenter(screen, "Saved: " + OUTPUT_FILE, y + 20, 0.7, COL_CYAN, 2);
            drawTextCenter(screen, "[R] Recalibrate   [ESC] Exit", WIN_H - 40, 0.65, COL_GRAY);

            cv::imshow("AutoCalibration", screen);
            int key = cv::waitKey(100);
            if (key == 27) break;
            if (key == 'r' || key == 'R') {
                captureStages[0].clear();
                captureStages[1].clear();
                worldAlignValid = false;
                worldAlign = cv::Mat();
                currentStage = STAGE_LEFT_TOP;
                calibResults.clear();
                statusMsg = "";
                state = STATE_STREAMING;
            }
            continue;
        }
    }

    // Cleanup
    for (size_t i = 0; i < cams.size(); ++i) {
        try { if (cams[i].streaming) cams[i].pipe->stop(); } catch (...) {}
    }
    cv::destroyAllWindows();
    std::cout << "\nExited." << std::endl;
    return 0;
}
