/**
 * Orbbec Femto Bolt - 可视化标定工具
 * 功能: 标定并显示角点检测结果，帮助判断数据质量
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <io.h>
#include <direct.h>
#include <iomanip>

using namespace std;
using namespace cv;

// ================= 用户修改区 =================
const int BOARD_WIDTH = 10;
const int BOARD_HEIGHT = 7;
const float SQUARE_SIZE = 50.0f; // 您的真实边长 (mm)

const string DATA_ROOT = "data";
const string SN_MASTER = "CL87B53001A";
const string SN_SLAVE_1 = "CL87B53003Z";
const string SN_SLAVE_2 = "CL87B53003T";

const int SKIP_STEP = 5;
// ============================================

void getFiles(string path, vector<string>& files) {
    intptr_t hFile = 0;
    struct _finddata_t fileinfo;
    string p;
    if ((hFile = _findfirst(p.assign(path).append("\\*.jpg").c_str(), &fileinfo)) != -1) {
        do {
            files.push_back(p.assign(path).append("\\").append(fileinfo.name));
        } while (_findnext(hFile, &fileinfo) == 0);
        _findclose(hFile);
    }
}

void calibratePair(const string& role, const string& snSource, const string& snTarget) {
    cout << "\n-----------------------------------------------------------" << endl;
    cout << ">>> 正在标定: " << role << " (" << snSource << ") ---> Master (" << snTarget << ")" << endl;
    cout << ">>> 【提示】请留意弹出的窗口，确认角点（彩色线）是否识别准确。" << endl;

    string dirSource = DATA_ROOT + "/" + snSource + "/color";
    string dirTarget = DATA_ROOT + "/" + snTarget + "/color";

    vector<string> filesSource, filesTarget;
    getFiles(dirSource, filesSource);
    getFiles(dirTarget, filesTarget);

    if (filesSource.empty() || filesTarget.empty()) {
        cerr << "❌ 错误: 找不到图片！" << endl;
        return;
    }

    Size boardSize(BOARD_WIDTH, BOARD_HEIGHT);
    vector<vector<Point2f>> pointsSource, pointsTarget;
    vector<vector<Point3f>> objectPoints;

    vector<Point3f> obj;
    for (int i = 0; i < BOARD_HEIGHT; i++)
        for (int j = 0; j < BOARD_WIDTH; j++)
            obj.push_back(Point3f(j * SQUARE_SIZE, i * SQUARE_SIZE, 0));

    int validPairs = 0;
    int totalFiles = min(filesSource.size(), filesTarget.size());

    // 创建可视化窗口
    namedWindow("Source View", WINDOW_NORMAL);
    namedWindow("Target View", WINDOW_NORMAL);
    resizeWindow("Source View", 640, 360);
    resizeWindow("Target View", 640, 360);

    for (int i = 0; i < totalFiles; i += SKIP_STEP) {
        Mat imgSource = imread(filesSource[i]);
        Mat imgTarget = imread(filesTarget[i]);
        if (imgSource.empty() || imgTarget.empty()) continue;

        Mat graySource, grayTarget;
        cvtColor(imgSource, graySource, COLOR_BGR2GRAY);
        cvtColor(imgTarget, grayTarget, COLOR_BGR2GRAY);

        vector<Point2f> cornersSource, cornersTarget;
        bool foundSource = findChessboardCorners(graySource, boardSize, cornersSource, CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_NORMALIZE_IMAGE);
        bool foundTarget = findChessboardCorners(grayTarget, boardSize, cornersTarget, CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_NORMALIZE_IMAGE);

        if (foundSource && foundTarget) {
            cornerSubPix(graySource, cornersSource, Size(11, 11), Size(-1, -1), TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 30, 0.1));
            cornerSubPix(grayTarget, cornersTarget, Size(11, 11), Size(-1, -1), TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 30, 0.1));

            pointsSource.push_back(cornersSource);
            pointsTarget.push_back(cornersTarget);
            objectPoints.push_back(obj);
            validPairs++;
            cout << "." << flush;

            // 可视化：画出角点
            drawChessboardCorners(imgSource, boardSize, cornersSource, foundSource);
            drawChessboardCorners(imgTarget, boardSize, cornersTarget, foundTarget);
            imshow("Source View", imgSource);
            imshow("Target View", imgTarget);
            waitKey(50); //甚至可以暂停一下让你看清楚: waitKey(0);
        }
    }
    cout << endl;
    destroyAllWindows(); // 关闭图片窗口

    if (validPairs < 10) { // 提高要求，至少要10组
        cerr << "\n❌ 有效数据太少 (" << validPairs << "组)! 请按照「黄金四原则」重新录制。" << endl;
        return;
    }

    cout << "  - 有效数据: " << validPairs << " 组，正在计算..." << endl;

    // 初始内参猜测 (1080P)
    Mat K1 = (Mat_<double>(3, 3) << 1000, 0, 960, 0, 1000, 540, 0, 0, 1);
    Mat K2 = (Mat_<double>(3, 3) << 1000, 0, 960, 0, 1000, 540, 0, 0, 1);
    Mat D1, D2, R, T, E, F;

    double rms = stereoCalibrate(objectPoints, pointsSource, pointsTarget,
        K1, D1, K2, D2,
        Size(1920, 1080), R, T, E, F,
        CALIB_USE_INTRINSIC_GUESS,
        TermCriteria(TermCriteria::COUNT + TermCriteria::EPS, 100, 1e-6));

    cout << "  ✅ 标定完成! RMS误差: " << rms << endl;

    cout << "\n⬇️⬇️⬇️ 复制到 PostProcess.cpp ⬇️⬇️⬇️\n" << endl;
    cout << "// " << role << " (" << snSource << ") -> Master" << endl;
    cout << "cv::Mat T_" << role << " = (cv::Mat_<float>(4, 4) << " << endl;

    cout << fixed << setprecision(6);
    for (int r = 0; r < 3; r++) {
        cout << "    ";
        for (int c = 0; c < 3; c++) {
            cout << R.at<double>(r, c) << "f, ";
        }
        cout << T.at<double>(r, 0) / 1000.0 << "f, // " << (r == 0 ? "x" : r == 1 ? "y" : "z") << " (m)" << endl;
    }
    cout << "    0.0f, 0.0f, 0.0f, 1.0f);" << endl;
    cout << "\n⬆️⬆️⬆️ 复制结束 ⬆️⬆️⬆️" << endl;
}

int main() {
    calibratePair("Slave1", SN_SLAVE_1, SN_MASTER);
    calibratePair("Slave2", SN_SLAVE_2, SN_MASTER);
    cout << "\n按回车退出..." << endl;
    cin.get();
    return 0;
}