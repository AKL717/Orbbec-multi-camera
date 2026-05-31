/**
 * Orbbec Femto Bolt - Auto Calibration Tool
 *
 * State machine:
 *   DETECTING  -> wait until all 3 cameras are connected
 *   STREAMING  -> cameras started, place chessboard in view
 *   CAPTURING  -> press SPACE when all cameras see the board
 *   COMPUTING  -> press C to compute, results saved to rotated.txt
 *   DONE       -> calibration complete, press ESC to exit
 */

#include "libobsensor/ObSensor.hpp"
#include "libobsensor/hpp/Error.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>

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

// ===================== CONFIG =====================
const std::string SN_MASTER  = "CL87B53001A";
const std::string SN_SLAVE_1 = "CL87B53003Z";
const std::string SN_SLAVE_2 = "CL87B53003T";
const int         EXPECTED_CAM_COUNT = 3;

const int   BOARD_COLS     = 10;
const int   BOARD_ROWS     = 7;
const float SQUARE_SIZE_MM = 50.0f;

const std::string OUTPUT_FILE = "C:/Users/Guadalajara/Desktop/rotated.txt";
const int MIN_CAPTURES   = 8;
const int IDEAL_CAPTURES = 15;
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
    bool valid;
};
struct CalibCapture {
    std::vector<CamPose> poses;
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
    if (sn == SN_MASTER)  return "Master";
    if (sn == SN_SLAVE_1) return "Slave1";
    if (sn == SN_SLAVE_2) return "Slave2";
    return "Unknown";
}

std::vector<cv::Point3f> generateBoardPoints() {
    std::vector<cv::Point3f> pts;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c)
            pts.push_back(cv::Point3f(c * SQUARE_SIZE_MM, r * SQUARE_SIZE_MM, 0.0f));
    return pts;
}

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
                          const std::vector<CalibResult>& results) {
    std::ofstream out(path);
    if (!out.is_open()) return false;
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
    SetConsoleCtrlHandler(ConsoleHandler, TRUE);

    const int WIN_W = 1920, WIN_H = 540;
    cv::namedWindow("AutoCalibration", cv::WINDOW_NORMAL);
    cv::resizeWindow("AutoCalibration", WIN_W, WIN_H);

    std::vector<std::string> expectedSNs = { SN_MASTER, SN_SLAVE_1, SN_SLAVE_2 };
    std::vector<cv::Point3f> objPoints = generateBoardPoints();
    cv::Size boardSize(BOARD_COLS, BOARD_ROWS);

    AppState state = STATE_DETECTING;
    std::vector<CamInstance> cams;
    std::vector<CalibCapture> captures;
    std::vector<CalibResult> calibResults;
    std::string statusMsg;

    ob::Context context;
    context.setLoggerSeverity(OB_LOG_SEVERITY_WARN);

    std::cout << "============================================\n"
              << "   Orbbec Femto Bolt - Auto Calibration\n"
              << "============================================\n"
              << "Board: " << BOARD_COLS << "x" << BOARD_ROWS
              << ", square: " << SQUARE_SIZE_MM << "mm\n"
              << "Expected cameras: " << EXPECTED_CAM_COUNT << "\n"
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

                    OBMultiDeviceSyncConfig syncCfg;
                    memset(&syncCfg, 0, sizeof(syncCfg));
                    syncCfg.framesPerTrigger = 1;
                    if (sn == SN_MASTER) {
                        syncCfg.syncMode = OB_MULTI_DEVICE_SYNC_MODE_PRIMARY;
                        syncCfg.triggerOutEnable = true;
                        primaryDevs.push_back(dev);
                    } else if (sn == SN_SLAVE_1 || sn == SN_SLAVE_2) {
                        syncCfg.syncMode = OB_MULTI_DEVICE_SYNC_MODE_SECONDARY;
                        syncCfg.trigger2ImageDelayUs = (sn == SN_SLAVE_1) ? 160 : 320;
                        secondaryDevs.push_back(dev);
                    } else {
                        continue;
                    }
                    dev->setMultiDeviceSyncConfig(syncCfg);
                }

                // -- Show splash while starting --
                cv::Mat splash(WIN_H, WIN_W, CV_8UC3, COL_BG);
                drawTextCenter(splash, "Starting cameras...", WIN_H / 2, 1.0, COL_YELLOW);
                cv::imshow("AutoCalibration", splash);
                cv::waitKey(1);

                auto startCamera = [&cams](std::shared_ptr<ob::Device> dev) {
                    CamInstance cam;
                    cam.sn = dev->getDeviceInfo()->serialNumber();
                    cam.role = roleFromSn(cam.sn);
                    cam.dev = dev;
                    cam.pipe = std::make_shared<ob::Pipeline>(dev);
                    cam.paramsValid = false;
                    cam.streaming = false;
                    cam.depthScale = 0.001f;

                    try {
                        // Configure streams with fallbacks
                        auto config = std::make_shared<ob::Config>();
                        try {
                            auto cp = cam.pipe->getStreamProfileList(OB_SENSOR_COLOR)
                                          ->getVideoStreamProfile(1920, 1080, OB_FORMAT_MJPG, 0);
                            if (cp) config->enableStream(cp);
                        } catch (...) {
                            try {
                                auto cp = cam.pipe->getStreamProfileList(OB_SENSOR_COLOR)
                                              ->getVideoStreamProfile(1920, 1080, OB_FORMAT_ANY, 0);
                                if (cp) config->enableStream(cp);
                            } catch (...) {
                                std::cout << "  [WARN] " << cam.sn << " using default color profile" << std::endl;
                            }
                        }
                        try {
                            auto dp = cam.pipe->getStreamProfileList(OB_SENSOR_DEPTH)
                                          ->getVideoStreamProfile(640, 576, OB_FORMAT_ANY, 0);
                            if (dp) config->enableStream(dp);
                        } catch (...) {
                            try {
                                auto dp = cam.pipe->getStreamProfileList(OB_SENSOR_DEPTH)
                                              ->getVideoStreamProfile(1024, 1024, OB_FORMAT_ANY, 0);
                                if (dp) config->enableStream(dp);
                            } catch (...) {
                                std::cout << "  [WARN] " << cam.sn << " using default depth profile" << std::endl;
                            }
                        }

                        // Start pipeline
                        cam.pipe->start(config);
                        cam.streaming = true;
                        std::cout << "  " << cam.role << " (" << cam.sn << ") pipeline started, waiting for frames..." << std::endl;

                        // Wait until we ACTUALLY receive frames (up to 10 seconds)
                        bool gotColor = false, gotDepth = false;
                        uint32_t actualCW = 0, actualCH = 0, actualDW = 0, actualDH = 0;
                        for (int k = 0; k < 50 && !(gotColor && gotDepth); ++k) {
                            auto fs = cam.pipe->waitForFrames(500);
                            if (!fs) continue;
                            auto cf = fs->colorFrame();
                            if (cf && cf->width() > 0) {
                                gotColor = true;
                                actualCW = cf->width();
                                actualCH = cf->height();
                            }
                            auto df = fs->depthFrame();
                            if (df && df->width() > 0) {
                                gotDepth = true;
                                actualDW = df->width();
                                actualDH = df->height();
                                cam.depthScale = df->getValueScale() * 0.001f;
                            }
                        }
                        std::cout << "  " << cam.role << " frames: color=" << actualCW << "x" << actualCH
                                  << " depth=" << actualDW << "x" << actualDH << std::endl;

                        if (!gotColor) {
                            std::cerr << "  [WARN] " << cam.sn << " no color frames received!" << std::endl;
                        }

                        // Read camera parameters (MUST have received frames first!)
                        OBCameraParam param;
                        bool paramOK = false;
                        // Try with actual dimensions first
                        if (actualCW > 0 && actualCH > 0 && actualDW > 0 && actualDH > 0) {
                            try {
                                param = cam.pipe->getCameraParamWithProfile(actualCW, actualCH, actualDW, actualDH);
                                if (param.rgbIntrinsic.fx > 1.0f) paramOK = true;
                            } catch (...) {}
                        }
                        // Fallback: getCameraParam without profile
                        if (!paramOK) {
                            try {
                                param = cam.pipe->getCameraParam();
                                if (param.rgbIntrinsic.fx > 1.0f) paramOK = true;
                            } catch (...) {}
                        }

                        if (paramOK) {
                            cam.colorK = buildIntrinsicMat(param.rgbIntrinsic);
                            cam.colorDist = buildDistCoeffs(param.rgbDistortion);
                            // Read D2C extrinsic (depth -> color transform)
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
                            // Last resort: use reasonable defaults for Femto Bolt 1080p
                            std::cerr << "[WARN] " << cam.sn << " getCameraParam returned invalid data! Using defaults." << std::endl;
                            cam.colorK = (cv::Mat_<double>(3, 3) << 1000.0, 0, 960.0, 0, 1000.0, 540.0, 0, 0, 1);
                            cam.colorDist = cv::Mat::zeros(8, 1, CV_64F);
                            cam.paramsValid = true;
                            std::cout << "[OK] " << cam.role << " (" << cam.sn << ") using DEFAULT intrinsics (fx=1000)" << std::endl;
                        }
                    }
                    catch (const ob::Error& e) {
                        std::cerr << "[ERROR] " << cam.sn << " start failed: " << e.getMessage() << std::endl;
                    }
                    cams.push_back(cam);
                };

                for (auto& d : secondaryDevs) { startCamera(d); Sleep(500); }
                Sleep(2000);
                for (auto& d : primaryDevs)   { startCamera(d); Sleep(500); }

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
            int panelH = WIN_H - 80;  // leave space for status bar
            cv::Mat canvas(WIN_H, WIN_W, CV_8UC3, COL_BG);
            std::vector<bool> detected(numCams, false);
            std::vector<std::vector<cv::Point2f>> allCorners(numCams);

            for (int i = 0; i < numCams; ++i) {
                cv::Mat panel;
                if (!cams[i].currentColor.empty()) {
                    cv::resize(cams[i].currentColor, panel, cv::Size(panelW, panelH));
                    cv::Mat gray;
                    cv::cvtColor(cams[i].currentColor, gray, cv::COLOR_BGR2GRAY);
                    std::vector<cv::Point2f> corners;
                    bool found = cv::findChessboardCorners(gray, boardSize, corners,
                        cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FAST_CHECK);
                    if (found) {
                        cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                            cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));
                        detected[i] = true;
                        allCorners[i] = corners;
                        float sx = (float)panelW / cams[i].currentColor.cols;
                        float sy = (float)panelH / cams[i].currentColor.rows;
                        std::vector<cv::Point2f> sc(corners.size());
                        for (size_t j = 0; j < corners.size(); ++j)
                            sc[j] = cv::Point2f(corners[j].x * sx, corners[j].y * sy);
                        cv::drawChessboardCorners(panel, boardSize, sc, true);
                    }
                } else {
                    panel = cv::Mat::zeros(panelH, panelW, CV_8UC3);
                }

                // Camera label
                cv::Scalar labelCol = detected[i] ? COL_GREEN : COL_RED;
                std::string label = cams[i].role + (detected[i] ? " [BOARD OK]" : " [no board]");
                cv::putText(panel, label, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, labelCol, 2);

                // Params status
                std::string paramStatus = cams[i].paramsValid ? "params OK" : "params FAIL";
                cv::putText(panel, paramStatus, cv::Point(10, 58),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cams[i].paramsValid ? COL_CYAN : COL_RED, 1);

                panel.copyTo(canvas(cv::Rect(i * panelW, 0, panelW, panelH)));

                // Vertical separator line
                if (i > 0)
                    cv::line(canvas, cv::Point(i * panelW, 0), cv::Point(i * panelW, panelH), COL_GRAY, 1);
            }

            // Status bar at bottom
            cv::rectangle(canvas, cv::Rect(0, panelH, WIN_W, 80), COL_BANNER, cv::FILLED);

            bool allDetected = true;
            for (int i = 0; i < numCams; ++i)
                if (!detected[i]) allDetected = false;

            // Progress bar
            int barX = 20, barY = panelH + 12, barW = 300, barH = 22;
            drawProgressBar(canvas, barX, barY, barW, barH,
                (int)captures.size(), IDEAL_CAPTURES,
                (int)captures.size() >= MIN_CAPTURES ? COL_GREEN : COL_YELLOW);
            std::string progText = "Captures: " + std::to_string(captures.size())
                + " / " + std::to_string(IDEAL_CAPTURES)
                + ((int)captures.size() >= MIN_CAPTURES ? "  (ready)" : "");
            cv::putText(canvas, progText, cv::Point(barX + barW + 15, barY + 17),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, COL_WHITE, 1);

            // Instructions
            std::string instrText;
            if (allDetected)
                instrText = "[SPACE] Capture   ";
            else
                instrText = "Place board in ALL camera views   ";
            if ((int)captures.size() >= MIN_CAPTURES)
                instrText += "[C] Compute & Save   ";
            instrText += "[R] Reset   [ESC] Exit";
            cv::putText(canvas, instrText, cv::Point(barX, panelH + 62),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, COL_GRAY, 1);

            // Movement instruction (critical for calibration quality)
            if (captures.size() > 0 && (int)captures.size() < IDEAL_CAPTURES) {
                drawTextCenter(canvas, ">>> MOVE the board to a DIFFERENT position/angle! <<<",
                    panelH + 90, 0.6, COL_YELLOW, 2);
            }

            // Big green text when all detected
            if (allDetected) {
                drawTextCenter(canvas, "ALL CAMERAS SEE THE BOARD - Press SPACE",
                    panelH + 60, 0.7, COL_GREEN, 2);
            }

            // Status message overlay
            if (!statusMsg.empty()) {
                drawTextCenter(canvas, statusMsg, panelH - 30, 0.8, COL_YELLOW, 2);
            }

            cv::imshow("AutoCalibration", canvas);
            int key = cv::waitKey(30);
            if (key == 27) break;

            // Reset captures
            if (key == 'r' || key == 'R') {
                captures.clear();
                statusMsg = "";
                std::cout << "[Reset] Captures cleared." << std::endl;
            }

            // ---- Capture (just save corners for stereoCalibrate) ----
            if (key == ' ' && allDetected) {
                CalibCapture capture;
                bool ok = true;
                for (int i = 0; i < numCams; ++i) {
                    CamPose pose;
                    pose.sn = cams[i].sn;
                    pose.valid = false;
                    if (!detected[i] || !cams[i].paramsValid || allCorners[i].empty()) {
                        ok = false;
                        capture.poses.push_back(pose);
                        continue;
                    }
                    // Refine corners to subpixel (same as Calibration.cpp)
                    cv::Mat gray;
                    cv::cvtColor(cams[i].currentColor, gray, cv::COLOR_BGR2GRAY);
                    cv::cornerSubPix(gray, allCorners[i], cv::Size(11, 11), cv::Size(-1, -1),
                        cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.1));

                    pose.corners = allCorners[i];  // std::vector deep copy (raw ordering)
                    pose.valid = true;
                    capture.poses.push_back(pose);
                }

                // Check board movement: compare with last capture
                if (ok && !captures.empty()) {
                    double maxShift = 0;
                    for (int i = 0; i < numCams; ++i) {
                        if (!capture.poses[i].valid || !captures.back().poses[i].valid) continue;
                        const auto& cur = capture.poses[i].corners;
                        const auto& prev = captures.back().poses[i].corners;
                        if (cur.size() != prev.size()) continue;
                        double sumDist = 0;
                        for (size_t j = 0; j < cur.size(); ++j) {
                            double dx = cur[j].x - prev[j].x;
                            double dy = cur[j].y - prev[j].y;
                            sumDist += std::sqrt(dx*dx + dy*dy);
                        }
                        double avgShift = sumDist / cur.size();
                        if (avgShift > maxShift) maxShift = avgShift;
                    }
                    if (maxShift < 30.0) {  // less than 30 pixels average movement
                        statusMsg = "Board didn't move enough! Move it first.";
                        std::cout << "[REJECTED] Board shift=" << std::fixed << std::setprecision(1) << maxShift
                                  << "px (need >30px). MOVE THE BOARD!" << std::endl;
                        ok = false;
                    } else {
                        std::cout << "[OK] Board shift=" << std::fixed << std::setprecision(1) << maxShift << "px" << std::endl;
                    }
                }

                if (ok) {
                    captures.push_back(capture);
                    statusMsg = "Captured #" + std::to_string(captures.size());
                    for (int i = 0; i < numCams; ++i) {
                        if (capture.poses[i].valid) {
                            auto& c0 = capture.poses[i].corners[0];
                            auto& cn = capture.poses[i].corners.back();
                            std::cout << "  " << cams[i].role << ": " << capture.poses[i].corners.size()
                                      << " corners [" << std::fixed << std::setprecision(0)
                                      << c0.x << "," << c0.y << "]->[" << cn.x << "," << cn.y << "]" << std::endl;
                        }
                    }
                    std::cout << "[Capture #" << captures.size() << "] OK" << std::endl;
                    state = STATE_CAPTURING;
                }
            }

            // ---- Compute & Save (stereoCalibrate method, same as Calibration.cpp) ----
            if ((key == 'c' || key == 'C') && (int)captures.size() >= MIN_CAPTURES) {
                std::cout << "\n========== COMPUTE (stereoCalibrate) ==========" << std::endl;
                std::cout << "numCams=" << numCams << " captures=" << captures.size() << std::endl;

                calibResults.clear();

                // Find master camera index
                int masterIdx = -1;
                for (int i = 0; i < numCams; ++i)
                    if (cams[i].sn == SN_MASTER) { masterIdx = i; break; }
                if (masterIdx < 0) masterIdx = 0;
                std::cout << "Master: cam[" << masterIdx << "] = " << cams[masterIdx].sn << std::endl;

                // Master = identity
                {
                    CalibResult res;
                    res.sn = cams[masterIdx].sn;
                    res.T_world_depth = cv::Mat::eye(4, 4, CV_64F);
                    res.rmsError = 0.0;
                    res.quality = "REFERENCE";
                    calibResults.push_back(res);
                }

                // For each slave camera, use stereoCalibrate to find R,T relative to master
                for (int ci = 0; ci < numCams; ++ci) {
                    if (ci == masterIdx) continue;
                    std::cout << "\n--- " << cams[ci].role << " (" << cams[ci].sn << ") ---" << std::endl;

                    // Collect matched corner point sets
                    std::vector<std::vector<cv::Point3f>> allObj;
                    std::vector<std::vector<cv::Point2f>> slavePts, masterPts;

                    for (size_t fi = 0; fi < captures.size(); ++fi) {
                        if ((int)captures[fi].poses.size() <= std::max(masterIdx, ci)) continue;
                        const CamPose& mp = captures[fi].poses[masterIdx];
                        const CamPose& sp = captures[fi].poses[ci];
                        if (!mp.valid || !sp.valid) continue;
                        if (mp.corners.empty() || sp.corners.empty()) continue;
                        if ((int)mp.corners.size() != BOARD_COLS * BOARD_ROWS) continue;
                        if ((int)sp.corners.size() != BOARD_COLS * BOARD_ROWS) continue;

                        slavePts.push_back(sp.corners);
                        masterPts.push_back(mp.corners);
                        allObj.push_back(objPoints);
                    }

                    std::cout << "  Valid point sets: " << slavePts.size() << std::endl;

                    if (slavePts.size() < 3) {
                        std::cerr << "  [ERROR] Not enough valid pairs (<3)!" << std::endl;
                        CalibResult res;
                        res.sn = cams[ci].sn;
                        res.T_world_depth = cv::Mat::eye(4, 4, CV_64F);
                        res.rmsError = 999.0;
                        res.quality = "FAILED";
                        calibResults.push_back(res);
                        continue;
                    }

                    // Print intrinsics for debugging
                    std::cout << "  Slave K: fx=" << std::fixed << std::setprecision(1)
                              << cams[ci].colorK.at<double>(0,0) << " fy=" << cams[ci].colorK.at<double>(1,1)
                              << " cx=" << cams[ci].colorK.at<double>(0,2) << " cy=" << cams[ci].colorK.at<double>(1,2) << std::endl;
                    std::cout << "  Master K: fx="
                              << cams[masterIdx].colorK.at<double>(0,0) << " fy=" << cams[masterIdx].colorK.at<double>(1,1)
                              << " cx=" << cams[masterIdx].colorK.at<double>(0,2) << " cy=" << cams[masterIdx].colorK.at<double>(1,2) << std::endl;

                    // ============================================================
                    // ROBUST iterative corner ordering fix using epipolar geometry
                    // ============================================================
                    // Problem: findChessboardCorners can return 2 orderings (180-deg
                    // ambiguity) and this can CHANGE between captures for the same
                    // camera. A global reverse can't fix per-capture mismatches.
                    //
                    // Solution:
                    //   1. Initial stereoCalibrate (try both global orderings)
                    //   2. Compute fundamental matrix from better result
                    //   3. Per-capture: use Sampson distance to detect and fix
                    //      slave ordering mismatches
                    //   4. Final stereoCalibrate with corrected orderings

                    cv::Size imgSize(1920, 1080);
                    cv::TermCriteria termCrit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 200, 1e-8);

                    // Step 1: Initial stereoCalibrate with both global orderings
                    auto slavePtsRev = slavePts;
                    for (auto& pts : slavePtsRev)
                        std::reverse(pts.begin(), pts.end());

                    cv::Mat K1a = cams[ci].colorK.clone(), D1a = cams[ci].colorDist.clone();
                    cv::Mat K2a = cams[masterIdx].colorK.clone(), D2a = cams[masterIdx].colorDist.clone();
                    cv::Mat R1, T1, E1, F1;
                    double rms1 = cv::stereoCalibrate(allObj, slavePts, masterPts,
                        K1a, D1a, K2a, D2a, imgSize, R1, T1, E1, F1,
                        cv::CALIB_FIX_INTRINSIC, termCrit);

                    cv::Mat K1b = cams[ci].colorK.clone(), D1b = cams[ci].colorDist.clone();
                    cv::Mat K2b = cams[masterIdx].colorK.clone(), D2b = cams[masterIdx].colorDist.clone();
                    cv::Mat R2, T2, E2, F2;
                    double rms2 = cv::stereoCalibrate(allObj, slavePtsRev, masterPts,
                        K1b, D1b, K2b, D2b, imgSize, R2, T2, E2, F2,
                        cv::CALIB_FIX_INTRINSIC, termCrit);

                    std::cout << "  Step1 RMS: orig=" << std::fixed << std::setprecision(4)
                              << rms1 << "  rev=" << rms2 << std::endl;

                    cv::Mat R_init, T_init;
                    if (rms2 < rms1) {
                        R_init = R2; T_init = T2;
                        slavePts = slavePtsRev;  // start from reversed
                        std::cout << "  Initial: using reversed ordering" << std::endl;
                    } else {
                        R_init = R1; T_init = T1;
                        std::cout << "  Initial: using original ordering" << std::endl;
                    }

                    // Step 2: Compute fundamental matrix F = K2^-T * [T]x * R * K1^-1
                    cv::Mat Tx = (cv::Mat_<double>(3,3) <<
                        0, -T_init.at<double>(2), T_init.at<double>(1),
                        T_init.at<double>(2), 0, -T_init.at<double>(0),
                        -T_init.at<double>(1), T_init.at<double>(0), 0);
                    cv::Mat K1inv = cams[ci].colorK.inv();
                    cv::Mat K2invT = cams[masterIdx].colorK.inv().t();
                    cv::Mat Fmat = K2invT * Tx * R_init * K1inv;

                    // Step 3: Per-capture epipolar ordering fix
                    int fixCount = 0;
                    for (size_t fi = 0; fi < slavePts.size(); ++fi) {
                        double err_orig = 0, err_rev = 0;
                        auto slaveRev = slavePts[fi];
                        std::reverse(slaveRev.begin(), slaveRev.end());

                        for (size_t j = 0; j < slavePts[fi].size(); ++j) {
                            cv::Mat p2 = (cv::Mat_<double>(3,1) << masterPts[fi][j].x, masterPts[fi][j].y, 1.0);

                            // Sampson distance for original slave ordering
                            cv::Mat p1o = (cv::Mat_<double>(3,1) << slavePts[fi][j].x, slavePts[fi][j].y, 1.0);
                            cv::Mat Fp1o = Fmat * p1o;
                            cv::Mat Ftp2o = Fmat.t() * p2;
                            double num_o = p2.dot(Fp1o);
                            err_orig += (num_o * num_o) / (
                                Fp1o.at<double>(0)*Fp1o.at<double>(0) + Fp1o.at<double>(1)*Fp1o.at<double>(1) +
                                Ftp2o.at<double>(0)*Ftp2o.at<double>(0) + Ftp2o.at<double>(1)*Ftp2o.at<double>(1) + 1e-10);

                            // Sampson distance for reversed slave ordering
                            cv::Mat p1r = (cv::Mat_<double>(3,1) << slaveRev[j].x, slaveRev[j].y, 1.0);
                            cv::Mat Fp1r = Fmat * p1r;
                            cv::Mat Ftp2r = Fmat.t() * p2;
                            double num_r = p2.dot(Fp1r);
                            err_rev += (num_r * num_r) / (
                                Fp1r.at<double>(0)*Fp1r.at<double>(0) + Fp1r.at<double>(1)*Fp1r.at<double>(1) +
                                Ftp2r.at<double>(0)*Ftp2r.at<double>(0) + Ftp2r.at<double>(1)*Ftp2r.at<double>(1) + 1e-10);
                        }
                        err_orig /= slavePts[fi].size();
                        err_rev /= slavePts[fi].size();

                        if (err_rev < err_orig * 0.5) {
                            slavePts[fi] = slaveRev;
                            fixCount++;
                            std::cout << "    capture[" << fi << "] FIXED (err " << std::setprecision(2) << err_orig << "->" << err_rev << ")" << std::endl;
                        }
                    }
                    std::cout << "  Step3 epipolar fix: " << fixCount << "/" << slavePts.size() << " captures reversed" << std::endl;

                    // Step 4: solvePnP per camera + SVD rigid registration in DEPTH space
                    // Each camera independently localizes the board in 3D using known geometry.
                    // Then we find the optimal rigid transform between the 3D point sets.
                    // This gives much better TRANSLATION than stereoCalibrate.
                    std::cout << "  Step4: solvePnP + SVD registration" << std::endl;

                    // D2C inverse matrices (color → depth)
                    cv::Mat Rd2c_s_inv = cams[ci].d2c_R.empty() ? cv::Mat::eye(3,3,CV_64F) : cams[ci].d2c_R.t();
                    cv::Mat td2c_s = cams[ci].d2c_t.empty() ? cv::Mat::zeros(3,1,CV_64F) : cams[ci].d2c_t;
                    cv::Mat Rd2c_m_inv = cams[masterIdx].d2c_R.empty() ? cv::Mat::eye(3,3,CV_64F) : cams[masterIdx].d2c_R.t();
                    cv::Mat td2c_m = cams[masterIdx].d2c_t.empty() ? cv::Mat::zeros(3,1,CV_64F) : cams[masterIdx].d2c_t;

                    std::vector<cv::Point3d> allSlavePts3D, allMasterPts3D;
                    int goodCaptures = 0;

                    for (size_t fi = 0; fi < slavePts.size(); ++fi) {
                        cv::Mat rvec_s, tvec_s, rvec_m, tvec_m;
                        bool ok_s = cv::solvePnP(objPoints, slavePts[fi], cams[ci].colorK, cams[ci].colorDist, rvec_s, tvec_s);
                        bool ok_m = cv::solvePnP(objPoints, masterPts[fi], cams[masterIdx].colorK, cams[masterIdx].colorDist, rvec_m, tvec_m);
                        if (!ok_s || !ok_m) continue;

                        // Validate: board must be in front of camera (z > 0)
                        if (tvec_s.at<double>(2) < 100.0 || tvec_m.at<double>(2) < 100.0) continue;

                        // Check reprojection error
                        std::vector<cv::Point2f> reproj_s, reproj_m;
                        cv::projectPoints(objPoints, rvec_s, tvec_s, cams[ci].colorK, cams[ci].colorDist, reproj_s);
                        cv::projectPoints(objPoints, rvec_m, tvec_m, cams[masterIdx].colorK, cams[masterIdx].colorDist, reproj_m);
                        double err_s = 0, err_m = 0;
                        for (int j = 0; j < (int)objPoints.size(); ++j) {
                            double dxs = reproj_s[j].x - slavePts[fi][j].x, dys = reproj_s[j].y - slavePts[fi][j].y;
                            double dxm = reproj_m[j].x - masterPts[fi][j].x, dym = reproj_m[j].y - masterPts[fi][j].y;
                            err_s += std::sqrt(dxs*dxs + dys*dys);
                            err_m += std::sqrt(dxm*dxm + dym*dym);
                        }
                        err_s /= objPoints.size();
                        err_m /= objPoints.size();
                        if (err_s > 2.0 || err_m > 2.0) {
                            std::cout << "    capture[" << fi << "] SKIPPED reproj err s=" << std::setprecision(2) << err_s << " m=" << err_m << std::endl;
                            continue;
                        }

                        cv::Mat R_s, R_m;
                        cv::Rodrigues(rvec_s, R_s);
                        cv::Rodrigues(rvec_m, R_m);

                        for (int j = 0; j < (int)objPoints.size(); ++j) {
                            cv::Mat p_obj = (cv::Mat_<double>(3,1) << (double)objPoints[j].x, (double)objPoints[j].y, (double)objPoints[j].z);

                            // Board → slave color → slave depth
                            cv::Mat p_s_color = R_s * p_obj + tvec_s;
                            cv::Mat p_s_depth = Rd2c_s_inv * (p_s_color - td2c_s);

                            // Board → master color → master depth
                            cv::Mat p_m_color = R_m * p_obj + tvec_m;
                            cv::Mat p_m_depth = Rd2c_m_inv * (p_m_color - td2c_m);

                            allSlavePts3D.push_back(cv::Point3d(p_s_depth.at<double>(0), p_s_depth.at<double>(1), p_s_depth.at<double>(2)));
                            allMasterPts3D.push_back(cv::Point3d(p_m_depth.at<double>(0), p_m_depth.at<double>(1), p_m_depth.at<double>(2)));
                        }
                        goodCaptures++;
                    }

                    std::cout << "  Good captures for SVD: " << goodCaptures << "/" << slavePts.size() << std::endl;
                    std::cout << "  3D correspondences: " << allMasterPts3D.size() << std::endl;

                    if (goodCaptures < 3) {
                        std::cerr << "  [ERROR] Not enough good solvePnP results!" << std::endl;
                        CalibResult res;
                        res.sn = cams[ci].sn;
                        res.T_world_depth = cv::Mat::eye(4, 4, CV_64F);
                        res.rmsError = 999.0;
                        res.quality = "FAILED";
                        calibResults.push_back(res);
                        continue;
                    }

                    // SVD rigid registration: find R,t such that p_master = R * p_slave + t
                    int Npts = (int)allMasterPts3D.size();
                    cv::Mat centroid_m = cv::Mat::zeros(3, 1, CV_64F);
                    cv::Mat centroid_s = cv::Mat::zeros(3, 1, CV_64F);
                    for (int j = 0; j < Npts; ++j) {
                        centroid_m.at<double>(0) += allMasterPts3D[j].x;
                        centroid_m.at<double>(1) += allMasterPts3D[j].y;
                        centroid_m.at<double>(2) += allMasterPts3D[j].z;
                        centroid_s.at<double>(0) += allSlavePts3D[j].x;
                        centroid_s.at<double>(1) += allSlavePts3D[j].y;
                        centroid_s.at<double>(2) += allSlavePts3D[j].z;
                    }
                    centroid_m /= Npts;
                    centroid_s /= Npts;

                    cv::Mat H = cv::Mat::zeros(3, 3, CV_64F);
                    for (int j = 0; j < Npts; ++j) {
                        cv::Mat pm = (cv::Mat_<double>(3,1) <<
                            allMasterPts3D[j].x - centroid_m.at<double>(0),
                            allMasterPts3D[j].y - centroid_m.at<double>(1),
                            allMasterPts3D[j].z - centroid_m.at<double>(2));
                        cv::Mat ps = (cv::Mat_<double>(3,1) <<
                            allSlavePts3D[j].x - centroid_s.at<double>(0),
                            allSlavePts3D[j].y - centroid_s.at<double>(1),
                            allSlavePts3D[j].z - centroid_s.at<double>(2));
                        H += ps * pm.t();
                    }

                    cv::SVD svd(H);
                    cv::Mat R_svd = svd.vt.t() * svd.u.t();
                    if (cv::determinant(R_svd) < 0) {
                        cv::Mat vt_fixed = svd.vt.clone();
                        vt_fixed.row(2) *= -1;
                        R_svd = vt_fixed.t() * svd.u.t();
                    }
                    cv::Mat t_svd = centroid_m - R_svd * centroid_s;

                    // Compute registration error (RMSE in mm)
                    double totalErr = 0;
                    for (int j = 0; j < Npts; ++j) {
                        cv::Mat ps = (cv::Mat_<double>(3,1) << allSlavePts3D[j].x, allSlavePts3D[j].y, allSlavePts3D[j].z);
                        cv::Mat pm = (cv::Mat_<double>(3,1) << allMasterPts3D[j].x, allMasterPts3D[j].y, allMasterPts3D[j].z);
                        cv::Mat diff = pm - (R_svd * ps + t_svd);
                        totalErr += diff.dot(diff);
                    }
                    double rmse_mm = std::sqrt(totalErr / Npts);

                    // Validation
                    double dist_mm = cv::norm(t_svd);
                    double trace_R = R_svd.at<double>(0,0) + R_svd.at<double>(1,1) + R_svd.at<double>(2,2);
                    double angle_deg = std::acos(std::max(-1.0, std::min(1.0, (trace_R - 1.0) / 2.0))) * 180.0 / CV_PI;

                    std::cout << "  SVD RMSE = " << std::setprecision(2) << rmse_mm << " mm" << std::endl;
                    std::cout << "  Inter-camera distance = " << std::setprecision(1) << dist_mm << " mm" << std::endl;
                    std::cout << "  Rotation angle = " << std::setprecision(1) << angle_deg << " deg" << std::endl;
                    std::cout << "  T = [" << std::setprecision(1) << t_svd.at<double>(0) << ", " << t_svd.at<double>(1) << ", " << t_svd.at<double>(2) << "] mm" << std::endl;

                    // Build 4x4 transform (mm → meters)
                    cv::Mat transform = cv::Mat::eye(4, 4, CV_64F);
                    R_svd.copyTo(transform(cv::Rect(0, 0, 3, 3)));
                    transform.at<double>(0, 3) = t_svd.at<double>(0) / 1000.0;
                    transform.at<double>(1, 3) = t_svd.at<double>(1) / 1000.0;
                    transform.at<double>(2, 3) = t_svd.at<double>(2) / 1000.0;

                    CalibResult res;
                    res.sn = cams[ci].sn;
                    res.T_world_depth = transform;
                    res.rmsError = rmse_mm;
                    res.quality = (rmse_mm < 5.0) ? "EXCELLENT"
                                : (rmse_mm < 15.0) ? "GOOD"
                                : (rmse_mm < 30.0) ? "OK"
                                : "POOR";
                    calibResults.push_back(res);

                    std::cout << "  Quality: " << res.quality << std::endl;
                    std::cout << "  4x4 matrix:" << std::endl;
                    for (int r = 0; r < 4; ++r) {
                        std::cout << "    ";
                        for (int c = 0; c < 4; ++c)
                            std::cout << std::fixed << std::setprecision(6) << std::setw(12) << transform.at<double>(r, c);
                        std::cout << std::endl;
                    }
                }

                std::cout << "\nTotal results: " << calibResults.size() << std::endl;
                if (!calibResults.empty() && saveTransformsToFile(OUTPUT_FILE, calibResults)) {
                    std::cout << "============================================\n"
                              << "  SAVED " << calibResults.size() << " cameras to: " << OUTPUT_FILE << "\n"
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
                   << std::fixed << std::setprecision(3) << r.rmsError << " px   [" << r.quality << "]";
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
                captures.clear();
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
