/**
 * DepthIntrinsicsCalib - 逐台优化 512x512 WFOV 深度内参
 *
 * 使用方式：
 *   三台相机启动后，聚焦当前激活的相机。将 ChArUco 板对准该相机，
 *   缓慢转动，程序自动检测 + 采集。采够后按 TAB 切下一台。
 *   三台都采够后按 C 计算并保存。
 *
 * 原理：
 *   1. 彩色帧 (1920x1080) 检测 ChArUco 角点
 *   2. solvePnP 得到标定板在彩色坐标系下的姿态
 *   3. D2C 将角点 3D 坐标从彩色系转到深度系（"真值" 3D 点）
 *   4. D2C 映射表反向查找：每个角点对应到深度图上的像素 (u,v)
 *   5. 多帧采集后 cv::calibrateCamera 优化 fx/fy/cx/cy + 畸变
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

// ===================== CONFIG =====================
const std::string SN_CAMERAS[] = { "CL87B53001A", "CL87B53003Z", "CL87B53003T" };
const int         NUM_CAMS = 3;

const std::string OUTPUT_FILE = "C:/Users/Guadalajara/Desktop/depth_intrinsics_optimized.txt";

const int   CHARUCO_SQUARES_X  = 8;
const int   CHARUCO_SQUARES_Y  = 6;
const float CHARUCO_SQUARE_LEN = 64.0f;
const float CHARUCO_MARKER_LEN = 47.0f;

const int DEPTH_TARGET_W = 512;
const int DEPTH_TARGET_H = 512;

const int MIN_CAPTURES   = 12;
const int IDEAL_CAPTURES = 20;
// ==================================================

static bool g_running = true;
BOOL WINAPI ConsoleHandler(DWORD signal) {
    if (signal == CTRL_C_EVENT || signal == CTRL_CLOSE_EVENT) { g_running = false; return TRUE; }
    return FALSE;
}

struct CamInstance {
    std::string sn;
    std::shared_ptr<ob::Device>   dev;
    std::shared_ptr<ob::Pipeline> pipe;
    cv::Mat currentColor;
    cv::Mat currentDepth;
    cv::Mat colorK;
    cv::Mat colorDist;
    cv::Mat d2c_R, d2c_t;
    float   depthScale;
    bool    paramsValid;
    bool    streaming;
    cv::Mat depthK_init, depthDist_init;
    cv::Mat depthK_opt, depthDist_opt;
    double  depthRmsOpt;
};

cv::Mat buildIntrinsicMat(const OBCameraIntrinsic& intr) {
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = intr.fx;  K.at<double>(1, 1) = intr.fy;
    K.at<double>(0, 2) = intr.cx;  K.at<double>(1, 2) = intr.cy;
    return K;
}

cv::Mat buildDistCoeffs(const OBCameraDistortion& dist) {
    return (cv::Mat_<double>(8, 1) <<
        dist.k1, dist.k2, dist.p1, dist.p2, dist.k3, dist.k4, dist.k5, dist.k6);
}

const cv::Scalar COL_GREEN (0, 255, 0);
const cv::Scalar COL_RED   (0, 0, 255);
const cv::Scalar COL_YELLOW(0, 220, 255);
const cv::Scalar COL_CYAN  (255, 220, 0);
const cv::Scalar COL_WHITE (255, 255, 255);
const cv::Scalar COL_GRAY  (160, 160, 160);
const cv::Scalar COL_BG    (40, 40, 40);
const cv::Scalar COL_BANNER(30, 30, 30);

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

int main() {
    _putenv("OPENCV_VIDEOIO_PRIORITY_MSMF=0");
    _putenv("OPENCV_VIDEOIO_PRIORITY_DSHOW=0");
    SetConsoleCtrlHandler(ConsoleHandler, TRUE);

    const int WIN_W = 1280, WIN_H = 720;
    cv::namedWindow("DepthIntrinsicsCalib", cv::WINDOW_NORMAL);
    cv::resizeWindow("DepthIntrinsicsCalib", WIN_W, WIN_H);

    cv::aruco::Dictionary aruco_dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_5X5_100);
    cv::aruco::CharucoBoard charucoBoard(
        cv::Size(CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
        CHARUCO_SQUARE_LEN, CHARUCO_MARKER_LEN, aruco_dict);
    cv::aruco::CharucoParameters charucoParams;
    charucoParams.tryRefineMarkers = true;
    cv::aruco::CharucoDetector charucoDetector(charucoBoard, charucoParams);
    const std::vector<cv::Point3f> boardCorners3D = charucoBoard.getChessboardCorners();

    enum State { STATE_DETECTING, STATE_STREAMING, STATE_DONE };
    State state = STATE_DETECTING;
    std::vector<CamInstance> cams;
    int activeCamIdx = 0;

    // 每台相机独立收集数据
    std::vector<std::vector<cv::Point3f>> allObjPts[NUM_CAMS];
    std::vector<std::vector<cv::Point2f>> allImgPts[NUM_CAMS];
    int captureCounts[NUM_CAMS] = {0, 0, 0};
    std::string statusMsg;

    // 自动采集状态
    int  autoStableFrames  = 0;
    int  autoCooldownFrames = 0;
    int  autoFlashFrames   = 0;
    const int AUTO_STABLE_MIN   = 8;
    const int AUTO_COOLDOWN_MAX = 45;
    const int AUTO_FLASH_MAX    = 8;

    ob::Context context;
    context.setLoggerSeverity(OB_LOG_SEVERITY_WARN);

    std::cout << "============================================\n"
              << "  Depth Intrinsics Calibration (One-at-a-time)\n"
              << "  Target: " << DEPTH_TARGET_W << "x" << DEPTH_TARGET_H << " depth\n"
              << "  Output: " << OUTPUT_FILE << "\n"
              << "  TAB: switch active camera\n"
              << "  C:   compute & save (all must have " << MIN_CAPTURES << "+ captures)\n"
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
                        for (int j = 0; j < NUM_CAMS; ++j)
                            if (SN_CAMERAS[j] == sn) { foundSNs.push_back(sn); break; }
                    } catch (...) {}
                }
            } catch (...) {}

            cv::Mat screen(WIN_H, WIN_W, CV_8UC3, COL_BG);
            drawTextCenter(screen, "Depth Intrinsics Calibration", 60, 1.2, COL_WHITE, 3);
            drawTextCenter(screen, "Detecting cameras...", 110, 0.8, COL_YELLOW);
            for (int i = 0; i < NUM_CAMS; ++i) {
                bool found = false;
                for (auto& f : foundSNs) if (f == SN_CAMERAS[i]) { found = true; break; }
                std::string line = "  [" + std::string(found ? "OK" : "..") + "]  " + SN_CAMERAS[i];
                cv::putText(screen, line, cv::Point(WIN_W / 2 - 200, 170 + i * 50),
                    cv::FONT_HERSHEY_SIMPLEX, 0.85, found ? COL_GREEN : COL_RED, 2);
            }
            cv::imshow("DepthIntrinsicsCalib", screen);
            if (cv::waitKey(100) == 27) break;

            if ((int)foundSNs.size() >= NUM_CAMS) {
                std::cout << "[OK] All cameras detected.\n" << std::endl;
                auto devList = context.queryDeviceList();
                for (uint32_t i = 0; i < devList->deviceCount(); ++i) {
                    auto dev = devList->getDevice(i);
                    std::string sn = dev->getDeviceInfo()->serialNumber();
                    bool ours = false;
                    for (int j = 0; j < NUM_CAMS; ++j) if (SN_CAMERAS[j] == sn) { ours = true; break; }
                    if (!ours) continue;

                    OBMultiDeviceSyncConfig syncCfg;
                    memset(&syncCfg, 0, sizeof(syncCfg));
                    syncCfg.syncMode = OB_MULTI_DEVICE_SYNC_MODE_FREE_RUN;
                    dev->setMultiDeviceSyncConfig(syncCfg);

                    CamInstance cam;
                    cam.sn = sn;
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
                        } catch (...) {}
                        try {
                            auto dp = cam.pipe->getStreamProfileList(OB_SENSOR_DEPTH)
                                          ->getVideoStreamProfile(DEPTH_TARGET_W, DEPTH_TARGET_H, OB_FORMAT_Y16, 30);
                            if (dp) config->enableStream(dp);
                        } catch (...) {}
                        config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ANY_SITUATION);
                        cam.pipe->disableFrameSync();
                        cam.pipe->start(config);
                        cam.streaming = true;
                    } catch (const ob::Error& e) {
                        std::cerr << "[ERROR] " << sn << " start: " << e.getMessage() << std::endl;
                    }
                    cams.push_back(cam);
                    Sleep(300);
                }

                Sleep(1500);
                for (size_t ci = 0; ci < cams.size(); ++ci) {
                    auto& cam = cams[ci];
                    if (!cam.streaming) continue;
                    OBCameraParam param;
                    bool ok = false;
                    try {
                        param = cam.pipe->getCameraParamWithProfile(1920, 1080, DEPTH_TARGET_W, DEPTH_TARGET_H);
                        if (param.rgbIntrinsic.fx > 1.0f && param.depthIntrinsic.fx > 1.0f) ok = true;
                    } catch (...) {}
                    if (!ok) {
                        try {
                            param = cam.pipe->getCameraParam();
                            if (param.rgbIntrinsic.fx > 1.0f && param.depthIntrinsic.fx > 1.0f) ok = true;
                        } catch (...) {}
                    }
                    if (ok) {
                        cam.colorK = buildIntrinsicMat(param.rgbIntrinsic);
                        cam.colorDist = buildDistCoeffs(param.rgbDistortion);
                        cam.depthK_init = buildIntrinsicMat(param.depthIntrinsic);
                        cam.depthDist_init = buildDistCoeffs(param.depthDistortion);
                        cam.d2c_R = cv::Mat(3, 3, CV_64F);
                        for (int r = 0; r < 3; r++)
                            for (int c = 0; c < 3; c++)
                                cam.d2c_R.at<double>(r, c) = (double)param.transform.rot[r * 3 + c];
                        cam.d2c_t = cv::Mat(3, 1, CV_64F);
                        cam.d2c_t.at<double>(0) = (double)param.transform.trans[0];
                        cam.d2c_t.at<double>(1) = (double)param.transform.trans[1];
                        cam.d2c_t.at<double>(2) = (double)param.transform.trans[2];
                        cam.paramsValid = true;

                        std::cout << "[OK] " << cam.sn
                                  << "  depthK: fx=" << std::fixed << std::setprecision(2) << cam.depthK_init.at<double>(0,0)
                                  << " fy=" << cam.depthK_init.at<double>(1,1)
                                  << " cx=" << cam.depthK_init.at<double>(0,2)
                                  << " cy=" << cam.depthK_init.at<double>(1,2) << std::endl;
                    } else {
                        std::cerr << "[ERROR] " << cam.sn << " getCameraParam failed" << std::endl;
                    }
                }
                // Sort cams to match SN_CAMERAS order so indices are consistent
                std::vector<CamInstance> sortedCams(NUM_CAMS);
                for (int i = 0; i < NUM_CAMS; ++i) {
                    for (size_t j = 0; j < cams.size(); ++j) {
                        if (cams[j].sn == SN_CAMERAS[i]) { sortedCams[i] = cams[j]; break; }
                    }
                }
                cams = sortedCams;

                state = STATE_STREAMING;
                activeCamIdx = 0;
                std::cout << "\n>>> Active camera: " << cams[activeCamIdx].sn
                          << "  Point board at THIS camera.\n" << std::endl;
            }
            for (int w = 0; w < 20 && g_running && state == STATE_DETECTING; ++w) {
                if (cv::waitKey(100) == 27) { g_running = false; break; }
            }
            continue;
        }

        // ========== STATE: STREAMING (one camera at a time) ==========
        if (state == STATE_STREAMING) {
            // Poll frames from ALL cameras (keep streaming alive)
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

            int nCams = (int)cams.size();
            if (activeCamIdx >= nCams) activeCamIdx = 0;
            CamInstance& activeCam = cams[activeCamIdx];

            // --- Full-screen feed for active camera ---
            const int BAR_H  = 100;
            const int FEED_W = WIN_W;
            const int FEED_H = WIN_H - BAR_H;
            cv::Mat canvas(WIN_H, WIN_W, CV_8UC3, COL_BG);

            // Active camera feed (full window width)
            cv::Mat feed;
            if (!activeCam.currentColor.empty()) {
                cv::resize(activeCam.currentColor, feed, cv::Size(FEED_W, FEED_H));
            } else {
                feed = cv::Mat(FEED_H, FEED_W, CV_8UC3, cv::Scalar(20, 20, 20));
            }

            // Detect ChArUco on active camera
            bool detected = false;
            std::vector<cv::Point2f> charucoCorners;
            std::vector<int> charucoIds;
            if (!activeCam.currentColor.empty()) {
                cv::Mat gray;
                cv::cvtColor(activeCam.currentColor, gray, cv::COLOR_BGR2GRAY);
                std::vector<std::vector<cv::Point2f>> markerCorners;
                std::vector<int> markerIds;
                charucoDetector.detectBoard(gray, charucoCorners, charucoIds, markerCorners, markerIds);
                detected = ((int)charucoCorners.size() >= 6);
                if (detected) {
                    float sx = (float)FEED_W / activeCam.currentColor.cols;
                    float sy = (float)FEED_H / activeCam.currentColor.rows;
                    for (size_t j = 0; j < charucoCorners.size(); ++j) {
                        cv::Point pt((int)(charucoCorners[j].x * sx), (int)(charucoCorners[j].y * sy));
                        cv::circle(feed, pt, 5, COL_GREEN, 2);
                        cv::putText(feed, std::to_string(charucoIds[j]),
                            cv::Point(pt.x + 6, pt.y - 6),
                            cv::FONT_HERSHEY_SIMPLEX, 0.3, COL_YELLOW, 1);
                    }
                }
            }

            // Active camera label + border
            cv::Scalar labelCol = detected ? COL_GREEN : COL_RED;
            cv::putText(feed, activeCam.sn + (detected ? "  [BOARD OK]" : "  [no board]"),
                cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.9, labelCol, 2);
            if (detected) {
                cv::rectangle(feed, cv::Rect(2, 2, FEED_W - 4, FEED_H - 4), COL_GREEN, 3);
            }
            feed.copyTo(canvas(cv::Rect(0, 0, FEED_W, FEED_H)));

            // --- Bottom bar: per-camera progress + instructions ---
            cv::rectangle(canvas, cv::Rect(0, FEED_H, WIN_W, BAR_H), COL_BANNER, cv::FILLED);

            // Auto-capture state update
            if (detected) { autoStableFrames++; }
            else          { autoStableFrames = 0; }
            if (autoCooldownFrames > 0) autoCooldownFrames--;
            if (autoFlashFrames   > 0) autoFlashFrames--;
            bool autoCaptureNow = (autoStableFrames >= AUTO_STABLE_MIN && autoCooldownFrames <= 0);

            // Three horizontal progress bars
            const int barY = FEED_H + 8;
            const int barW = (WIN_W - 60) / nCams;
            for (int i = 0; i < nCams; ++i) {
                int bx = 15 + i * (barW + 15);
                bool isActive = (i == activeCamIdx);
                cv::Scalar tc = isActive ? COL_WHITE : COL_GRAY;
                cv::Scalar bc = (captureCounts[i] >= IDEAL_CAPTURES) ? COL_GREEN
                              : (captureCounts[i] >= MIN_CAPTURES) ? COL_CYAN
                              : (isActive ? COL_YELLOW : COL_GRAY);

                if (isActive) {
                    cv::rectangle(canvas, cv::Rect(bx - 3, barY - 3, barW + 6, 52), COL_YELLOW, 2);
                }

                cv::putText(canvas, (isActive ? ">> " : "   ") + cams[i].sn,
                    cv::Point(bx, barY + 12), cv::FONT_HERSHEY_SIMPLEX, 0.45, tc, 1);
                drawProgressBar(canvas, bx, barY + 18, barW, 12,
                    captureCounts[i], IDEAL_CAPTURES, bc);
                std::string cntStr = std::to_string(captureCounts[i]) + "/" + std::to_string(IDEAL_CAPTURES);
                cv::putText(canvas, cntStr, cv::Point(bx + 5, barY + 40),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, tc, 1);
            }

            // Instructions
            std::string instr;
            if (detected && autoCooldownFrames > 0)
                instr = "Cooling... " + std::to_string(autoCooldownFrames / 30 + 1) + "s  ";
            else if (detected)
                instr = "Auto-capturing...  ";
            else
                instr = "Point board at " + activeCam.sn + "  ";
            if (captureCounts[activeCamIdx] >= MIN_CAPTURES) instr += "[TAB] Next  ";
            bool anyReady = false;
            for (int i = 0; i < nCams; ++i)
                if (captureCounts[i] >= MIN_CAPTURES) anyReady = true;
            if (anyReady) instr += "[C] Compute (ready cameras only)  ";
            instr += "[R] Reset  [ESC] Exit";
            cv::putText(canvas, instr, cv::Point(15, FEED_H + 78),
                cv::FONT_HERSHEY_SIMPLEX, 0.42, COL_GRAY, 1);

            if (!statusMsg.empty())
                cv::putText(canvas, statusMsg, cv::Point(15, FEED_H + 95),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, COL_YELLOW, 1);

            // Auto-capture flash (overlay on feed area)
            if (autoFlashFrames > 0 && detected) {
                double alpha = (double)autoFlashFrames / AUTO_FLASH_MAX * 0.35;
                cv::Mat flashOverlay;
                canvas(cv::Rect(0, 0, FEED_W, FEED_H)).copyTo(flashOverlay);
                flashOverlay.setTo(cv::Scalar(0, 150, 0));
                cv::addWeighted(flashOverlay, alpha, canvas(cv::Rect(0, 0, FEED_W, FEED_H)), 1.0 - alpha, 0,
                    canvas(cv::Rect(0, 0, FEED_W, FEED_H)));
            }

            cv::imshow("DepthIntrinsicsCalib", canvas);
            int key = cv::waitKey(30);
            if (key == 27) break;

            // Auto-advance when IDEAL_CAPTURES reached
            if (captureCounts[activeCamIdx] >= IDEAL_CAPTURES && activeCamIdx + 1 < nCams) {
                int nextIdx = activeCamIdx + 1;
                if (captureCounts[nextIdx] < IDEAL_CAPTURES) {
                    activeCamIdx = nextIdx;
                    autoStableFrames = 0;
                    autoCooldownFrames = 0;
                    autoFlashFrames = 0;
                    std::cout << "\n>>> [" << cams[activeCamIdx - 1].sn << " done] -> " << cams[activeCamIdx].sn
                              << "  [" << (activeCamIdx + 1) << "/" << nCams << "]" << std::endl;
                    continue;
                }
            }

            // TAB / N: manual switch to next camera
            if (key == 9 || key == 'n' || key == 'N') {
                activeCamIdx = (activeCamIdx + 1) % nCams;
                autoStableFrames = 0;
                autoCooldownFrames = 0;
                autoFlashFrames = 0;
                std::cout << "\n>>> Active camera: " << cams[activeCamIdx].sn
                          << "  [" << (activeCamIdx + 1) << "/" << nCams << "]" << std::endl;
            }

            // R: reset CURRENT camera
            if (key == 'r' || key == 'R') {
                int camIdx = -1;
                for (int j = 0; j < NUM_CAMS; ++j)
                    if (SN_CAMERAS[j] == activeCam.sn) { camIdx = j; break; }
                if (camIdx >= 0) {
                    allObjPts[camIdx].clear();
                    allImgPts[camIdx].clear();
                    captureCounts[camIdx] = 0;
                }
                autoStableFrames = 0;
                autoCooldownFrames = 0;
                std::cout << "[Reset] " << activeCam.sn << std::endl;
            }

            // Auto-capture OR SPACE (active camera only)
            if ((key == ' ' || autoCaptureNow) && detected && activeCam.paramsValid) {
                int camIdx = -1;
                for (int j = 0; j < NUM_CAMS; ++j)
                    if (SN_CAMERAS[j] == activeCam.sn) { camIdx = j; break; }
                if (camIdx < 0) { continue; }

                // --- SolvePnP ---
                std::vector<cv::Point3f> objPts;
                std::vector<cv::Point2f> imgPts;
                for (size_t k = 0; k < charucoIds.size(); ++k) {
                    int id = charucoIds[k];
                    if (id >= 0 && id < (int)boardCorners3D.size()) {
                        objPts.push_back(boardCorners3D[id]);
                        imgPts.push_back(charucoCorners[k]);
                    }
                }
                if (objPts.size() < 6) {
                    if (autoCaptureNow) autoCooldownFrames = 30;
                    continue;
                }

                cv::Mat rvec, tvec;
                if (!cv::solvePnP(objPts, imgPts, activeCam.colorK, activeCam.colorDist, rvec, tvec)) {
                    if (autoCaptureNow) autoCooldownFrames = 30;
                    continue;
                }

                // Skip if board barely moved vs last capture
                if (!allObjPts[camIdx].empty() && autoCaptureNow) {
                    // Reproject first corner from last frame's data onto current image and compare
                    const auto& lastImg = allImgPts[camIdx].back();
                    const auto& lastObj = allObjPts[camIdx].back();
                    if (lastImg.size() >= 4 && lastObj.size() >= 4) {
                        double sumShift = 0;
                        int n = std::min(4, (int)lastImg.size());
                        for (int s = 0; s < n; ++s) {
                            // Project last 3D point using current rvec/tvec (rough check)
                            cv::Mat p3d = (cv::Mat_<double>(3,1) << (double)lastObj[s].x, (double)lastObj[s].y, (double)lastObj[s].z);
                            cv::Mat R;
                            cv::Rodrigues(rvec, R);
                            cv::Mat proj = R * p3d + tvec;
                            cv::Mat proj2d = activeCam.colorK * proj;
                            double u_proj = proj2d.at<double>(0) / proj2d.at<double>(2);
                            double v_proj = proj2d.at<double>(1) / proj2d.at<double>(2);
                            double dx = u_proj - lastImg[s].x;
                            double dy = v_proj - lastImg[s].y;
                            sumShift += std::sqrt(dx*dx + dy*dy);
                        }
                        double avgShift = sumShift / n;
                        if (avgShift < 30.0) {
                            if (autoCaptureNow) autoCooldownFrames = 30;
                            statusMsg = "Board didn't move enough";
                            continue;
                        }
                    }
                }

                // --- Build correspondence: 3D in depth frame ↔ 2D in depth image ---
                // D2C forward matching: for each depth pixel near the expected position,
                // unproject to 3D (pinhole, NO undistortion — ToF pixels map directly
                // to ray angles), project to color via D2C, compare with detected corner.
                std::vector<cv::Point3f> frameObjPts;
                std::vector<cv::Point2f> frameImgPts;

                cv::Mat R_b2c;
                cv::Rodrigues(rvec, R_b2c);
                const cv::Mat& Rd2c   = activeCam.d2c_R;
                const cv::Mat& td2c   = activeCam.d2c_t;
                cv::Mat Rd2c_T = Rd2c.t();
                double fx_c = activeCam.colorK.at<double>(0,0);
                double fy_c = activeCam.colorK.at<double>(1,1);
                double cx_c = activeCam.colorK.at<double>(0,2);
                double cy_c = activeCam.colorK.at<double>(1,2);
                double fx_d = activeCam.depthK_init.at<double>(0,0);
                double fy_d = activeCam.depthK_init.at<double>(1,1);
                double cx_d = activeCam.depthK_init.at<double>(0,2);
                double cy_d = activeCam.depthK_init.at<double>(1,2);
                double depthScale_mm = activeCam.depthScale * 1000.0;

                for (size_t k = 0; k < objPts.size(); ++k) {
                    cv::Mat pb = (cv::Mat_<double>(3,1) <<
                        (double)objPts[k].x, (double)objPts[k].y, (double)objPts[k].z);
                    cv::Mat pc = R_b2c * pb + tvec;  // mm, color frame
                    cv::Mat pd_3d = Rd2c_T * (pc - td2c);  // mm, depth frame

                    double Z_exp = pd_3d.at<double>(2);
                    if (Z_exp < 100.0) continue;

                    float ud_center = (float)(fx_d * pd_3d.at<double>(0) / Z_exp + cx_d);
                    float vd_center = (float)(fy_d * pd_3d.at<double>(1) / Z_exp + cy_d);

                    float targetUc = imgPts[k].x;
                    float targetVc = imgPts[k].y;
                    float bestDist = 999999.0f;
                    int   bestUd = -1, bestVd = -1;
                    // Larger window for cameras with high factory distortion
                    int searchR = 25;
                    int wMin = std::max(0, (int)ud_center - searchR);
                    int wMax = std::min(DEPTH_TARGET_W - 1, (int)ud_center + searchR);
                    int hMin = std::max(0, (int)vd_center - searchR);
                    int hMax = std::min(DEPTH_TARGET_H - 1, (int)vd_center + searchR);

                    for (int vd = hMin; vd <= hMax; ++vd) {
                        for (int ud = wMin; ud <= wMax; ++ud) {
                            uint16_t raw = activeCam.currentDepth.at<uint16_t>(vd, ud);
                            if (raw == 0) continue;
                            double Zmm = raw * depthScale_mm;

                            // Pinhole unprojection (no undistort — ToF depth is not optically distorted)
                            cv::Mat pd_actual = (cv::Mat_<double>(3,1) <<
                                (ud - cx_d) * Zmm / fx_d,
                                (vd - cy_d) * Zmm / fy_d,
                                Zmm);
                            cv::Mat pc_mapped = Rd2c * pd_actual + td2c;
                            if (pc_mapped.at<double>(2) <= 0) continue;
                            double uc_mapped = fx_c * pc_mapped.at<double>(0) / pc_mapped.at<double>(2) + cx_c;
                            double vc_mapped = fy_c * pc_mapped.at<double>(1) / pc_mapped.at<double>(2) + cy_c;

                            float du = (float)(uc_mapped - targetUc);
                            float dv = (float)(vc_mapped - targetVc);
                            float d = du * du + dv * dv;
                            if (d < bestDist) { bestDist = d; bestUd = ud; bestVd = vd; }
                        }
                    }
                    if (bestUd >= 0 && bestDist < 25.0f) {
                        frameObjPts.push_back(cv::Point3f(
                            (float)pd_3d.at<double>(0),
                            (float)pd_3d.at<double>(1),
                            (float)Z_exp));
                        frameImgPts.push_back(cv::Point2f((float)bestUd, (float)bestVd));
                    }
                }

                if (frameObjPts.size() >= 8) {
                    allObjPts[camIdx].push_back(frameObjPts);
                    allImgPts[camIdx].push_back(frameImgPts);
                    captureCounts[camIdx]++;
                    int n = captureCounts[camIdx];
                    std::cout << "[Capture] " << activeCam.sn
                              << " #" << n << "  corners=" << frameObjPts.size() << std::endl;
                    statusMsg = activeCam.sn + " #" + std::to_string(n) + " OK";
                    if (autoCaptureNow) {
                        autoCooldownFrames = AUTO_COOLDOWN_MAX;
                        autoFlashFrames = AUTO_FLASH_MAX;
                    }
                } else if (autoCaptureNow) {
                    autoCooldownFrames = 30;
                }
            }

            // ---- C: 三台都够 → 计算并保存 ----
            if ((key == 'c' || key == 'C') && anyReady) {
                std::cout << "\n========== OPTIMIZING DEPTH INTRINSICS ==========\n" << std::endl;
                std::ofstream out(OUTPUT_FILE, std::ios::app);  // append mode
                if (!out.is_open()) {
                    statusMsg = "ERROR: Cannot open " + OUTPUT_FILE;
                    continue;
                }

                int computed = 0;
                for (int ci = 0; ci < nCams; ++ci) {
                    int camIdx = -1;
                    for (int j = 0; j < NUM_CAMS; ++j)
                        if (SN_CAMERAS[j] == cams[ci].sn) { camIdx = j; break; }
                    if (camIdx < 0 || allObjPts[camIdx].empty()
                        || captureCounts[camIdx] < MIN_CAPTURES) continue;

                    int nViews = (int)allObjPts[camIdx].size();
                    std::cout << "--- " << cams[ci].sn << " (" << nViews << " views) ---" << std::endl;

                    cv::Mat K_opt = cams[ci].depthK_init.clone();
                    cv::Mat D_opt = cams[ci].depthDist_init.clone();
                    std::vector<cv::Mat> rvecs, tvecs;
                    double rms = 0;

                    try {
                        rms = cv::calibrateCamera(
                            allObjPts[camIdx], allImgPts[camIdx],
                            cv::Size(DEPTH_TARGET_W, DEPTH_TARGET_H),
                            K_opt, D_opt, rvecs, tvecs,
                            cv::CALIB_USE_INTRINSIC_GUESS
                                | cv::CALIB_FIX_FOCAL_LENGTH
                                | cv::CALIB_FIX_PRINCIPAL_POINT
                                | cv::CALIB_FIX_ASPECT_RATIO
                                | cv::CALIB_ZERO_TANGENT_DIST
                                | cv::CALIB_FIX_K4
                                | cv::CALIB_FIX_K5
                                | cv::CALIB_FIX_K6
                        );
                    } catch (const cv::Exception& e) {
                        std::cerr << "  [ERROR] " << e.what() << std::endl;
                        K_opt = cams[ci].depthK_init.clone();
                        D_opt = cams[ci].depthDist_init.clone();
                        rms = 999;
                    }

                    cams[ci].depthK_opt = K_opt;
                    cams[ci].depthDist_opt = D_opt;
                    cams[ci].depthRmsOpt = rms;
                    computed++;

                    std::cout << std::fixed << std::setprecision(4);
                    std::cout << "  RMS reprojection error: " << rms << " px\n";
                    std::cout << "  --- INIT (SDK) ---\n";
                    std::cout << "  fx=" << cams[ci].depthK_init.at<double>(0,0)
                              << " fy=" << cams[ci].depthK_init.at<double>(1,1)
                              << " cx=" << cams[ci].depthK_init.at<double>(0,2)
                              << " cy=" << cams[ci].depthK_init.at<double>(1,2) << "\n";
                    std::cout << "  k1=" << cams[ci].depthDist_init.at<double>(0)
                              << " k2=" << cams[ci].depthDist_init.at<double>(1)
                              << " k3=" << cams[ci].depthDist_init.at<double>(4) << "\n";
                    std::cout << "  --- OPTIMIZED ---\n";
                    std::cout << "  fx=" << K_opt.at<double>(0,0) << " fy=" << K_opt.at<double>(1,1)
                              << " cx=" << K_opt.at<double>(0,2) << " cy=" << K_opt.at<double>(1,2) << "\n";
                    std::cout << "  k1=" << D_opt.at<double>(0) << " k2=" << D_opt.at<double>(1)
                              << " k3=" << D_opt.at<double>(4) << "\n";
                    double dfx = (K_opt.at<double>(0,0) - cams[ci].depthK_init.at<double>(0,0)) / cams[ci].depthK_init.at<double>(0,0) * 100;
                    double dfy = (K_opt.at<double>(1,1) - cams[ci].depthK_init.at<double>(1,1)) / cams[ci].depthK_init.at<double>(1,1) * 100;
                    std::cout << "  Delta fx=" << std::setprecision(3) << dfx << "%  fy=" << dfy << "%\n" << std::endl;

                    out << cams[ci].sn << "\n";
                    out << "K " << std::setprecision(12)
                        << K_opt.at<double>(0,0) << " " << K_opt.at<double>(0,1) << " " << K_opt.at<double>(0,2) << " "
                        << K_opt.at<double>(1,0) << " " << K_opt.at<double>(1,1) << " " << K_opt.at<double>(1,2) << " "
                        << K_opt.at<double>(2,0) << " " << K_opt.at<double>(2,1) << " " << K_opt.at<double>(2,2) << "\n";
                    out << "D " << std::setprecision(12)
                        << D_opt.at<double>(0) << " " << D_opt.at<double>(1) << " "
                        << D_opt.at<double>(2) << " " << D_opt.at<double>(3) << " "
                        << D_opt.at<double>(4) << " " << D_opt.at<double>(5) << " "
                        << D_opt.at<double>(6) << " " << D_opt.at<double>(7) << "\n";
                    out << "RMS " << rms << "\n\n";
                }
                out.close();
                std::cout << "============================================\n"
                          << "  Computed " << computed << " camera(s), appended to: " << OUTPUT_FILE << "\n"
                          << "============================================\n" << std::endl;
                state = STATE_DONE;
            }
            continue;
        }

        // ========== STATE: DONE ==========
        if (state == STATE_DONE) {
            cv::Mat screen(WIN_H, WIN_W, CV_8UC3, COL_BG);
            drawTextCenter(screen, "Depth Intrinsics Optimized!", 80, 1.3, COL_GREEN, 3);
            int y = 160;
            for (size_t i = 0; i < cams.size(); ++i) {
                if (cams[i].depthK_opt.empty()) continue;
                std::stringstream ss;
                ss << cams[i].sn << "  RMS=" << std::fixed << std::setprecision(4) << cams[i].depthRmsOpt
                   << "  fx=" << std::setprecision(2) << cams[i].depthK_opt.at<double>(0,0)
                   << " fy=" << cams[i].depthK_opt.at<double>(1,1);
                cv::putText(screen, ss.str(), cv::Point(WIN_W / 2 - 380, y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, COL_GREEN, 2);
                y += 45;
            }
            drawTextCenter(screen, "Saved: " + OUTPUT_FILE, y + 20, 0.7, COL_CYAN, 2);
            drawTextCenter(screen, "[R] Recalibrate  [ESC] Exit", WIN_H - 40, 0.65, COL_GRAY);
            cv::imshow("DepthIntrinsicsCalib", screen);
            int key = cv::waitKey(100);
            if (key == 27) break;
            if (key == 'r' || key == 'R') {
                for (int i = 0; i < NUM_CAMS; ++i) {
                    allObjPts[i].clear(); allImgPts[i].clear();
                    captureCounts[i] = 0;
                }
                for (auto& cam : cams) {
                    cam.depthK_opt = cv::Mat();
                    cam.depthDist_opt = cv::Mat();
                }
                activeCamIdx = 0;
                autoStableFrames = 0;
                autoCooldownFrames = 0;
                statusMsg = "";
                state = STATE_STREAMING;
            }
        }
    }

    for (auto& cam : cams) {
        try { if (cam.streaming) cam.pipe->stop(); } catch (...) {}
    }
    cv::destroyAllWindows();
    std::cout << "\nExited." << std::endl;
    return 0;
}
