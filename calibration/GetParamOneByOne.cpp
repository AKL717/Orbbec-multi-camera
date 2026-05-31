/**
 * Orbbec Femto Bolt - 单机参数提取工具
 * 操作：请只连接一台相机，运行此程序，它会输出该相机的精准参数代码。
 */

#include "libobsensor/ObSensor.hpp"
#include <iostream>
#include <iomanip>
#include <thread>

int main() {
    ob::Context ctx;
    ctx.setLoggerSeverity(OB_LOG_SEVERITY_ERROR);
    auto devList = ctx.queryDeviceList();

    if (devList->deviceCount() == 0) {
        std::cerr << "❌ 未检测到设备！请连接一台相机。" << std::endl;
        return -1;
    }

    // 只取第一台设备
    auto dev = devList->getDevice(0);
    std::string sn = dev->getDeviceInfo()->serialNumber();
    std::cout << ">>> 正在读取设备: " << sn << " (请确保只连接了这一台)" << std::endl;

    try {
        ob::Pipeline pipe(dev);
        auto config = std::make_shared<ob::Config>();

        // ⚠️ 关键：必须请求 640x576 分辨率！
        // 因为您的离线图片是 576p 的，内参必须匹配！
        try {
            auto profiles = pipe.getStreamProfileList(OB_SENSOR_DEPTH);
            auto profile = profiles->getVideoStreamProfile(640, 576, OB_FORMAT_ANY, 30);
            config->enableStream(profile);
        }
        catch (...) {
            std::cerr << "❌ 错误：无法开启 640x576 模式，请检查相机固件或USB连接。" << std::endl;
            return -1;
        }

        pipe.start(config);

        // 等待数据稳定
        float scale = 1.0f;
        for (int i = 0; i < 30; i++) {
            auto frames = pipe.waitForFrames(100);
            if (frames && frames->depthFrame()) {
                scale = frames->depthFrame()->getValueScale();
            }
        }

        // 读取参数
        OBCameraParam param = pipe.getCameraParam();
        pipe.stop();

        // ================= 输出代码块 =================
        std::cout << "\n\n//Copy This Block For Device: " << sn << std::endl;
        std::cout << "if (sn == \"" << sn << "\") {" << std::endl;
        std::cout << "    // 真实内参 (640x576)" << std::endl;
        std::cout << "    fx = " << param.depthIntrinsic.fx << "f;" << std::endl;
        std::cout << "    fy = " << param.depthIntrinsic.fy << "f;" << std::endl;
        std::cout << "    cx = " << param.depthIntrinsic.cx << "f;" << std::endl;
        std::cout << "    cy = " << param.depthIntrinsic.cy << "f;" << std::endl;
        std::cout << "    scale = " << scale * 0.001f << "f;" << std::endl;
        std::cout << "    // 工厂 D2C 矩阵" << std::endl;
        std::cout << "    d2c = (cv::Mat_<float>(4, 4) << " << std::fixed << std::setprecision(6) << std::endl;
        for (int r = 0; r < 3; r++) {
            std::cout << "        ";
            for (int c = 0; c < 3; c++) std::cout << param.transform.rot[r * 3 + c] << "f, ";
            std::cout << param.transform.trans[r] / 1000.0f << "f, // T (m)" << std::endl;
        }
        std::cout << "        0.0f, 0.0f, 0.0f, 1.0f);" << std::endl;
        std::cout << "}" << std::endl;
        // ==============================================

    }
    catch (ob::Error& e) {
        std::cerr << "读取异常: " << e.getMessage() << std::endl;
    }

    std::cout << "\n请复制上面的 if 代码块备用。" << std::endl;
    std::cin.get();
    return 0;
}