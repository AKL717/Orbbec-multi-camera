/**
 * Orbbec Femto Bolt - 真实参数读取工具 (基于官方 PointCloud.cpp 逻辑)
 * 必须先 start() 才能读到 D2C 和内参
 */

#include "libobsensor/ObSensor.hpp"
#include <iostream>
#include <iomanip>
#include <thread>
#include <vector>

 // 辅助打印：直接输出可供 PostProcess 使用的代码格式
void printCodeFormat(const std::string& sn, const OBCameraParam& param, float scale) {
    std::cout << "\n// ==========================================" << std::endl;
    std::cout << "// 设备: " << sn << " 的真实参数" << std::endl;
    std::cout << "// ==========================================" << std::endl;

    std::cout << "// [1] 深度比例 (Scale)" << std::endl;
    std::cout << "const float SCALE_" << sn << " = " << scale * 0.001f << "f;" << std::endl;

    std::cout << "// [2] 真实内参 (640x576)" << std::endl;
    std::cout << "const float FX_" << sn << " = " << param.depthIntrinsic.fx << "f;" << std::endl;
    std::cout << "const float FY_" << sn << " = " << param.depthIntrinsic.fy << "f;" << std::endl;
    std::cout << "const float CX_" << sn << " = " << param.depthIntrinsic.cx << "f;" << std::endl;
    std::cout << "const float CY_" << sn << " = " << param.depthIntrinsic.cy << "f;" << std::endl;

    std::cout << "// [3] 物理偏差 D2C (Depth -> Color)" << std::endl;
    // 检查是否有效
    bool valid = (abs(param.transform.trans[0]) > 0.0001);

    std::cout << "cv::Mat D2C_" << sn << " = (cv::Mat_<float>(4, 4) << " << std::fixed << std::setprecision(6) << std::endl;
    if (valid) {
        for (int r = 0; r < 3; r++) {
            std::cout << "    ";
            for (int c = 0; c < 3; c++) std::cout << param.transform.rot[r * 3 + c] << "f, ";
            // 注意：SDK单位是毫米，我们转成米
            std::cout << param.transform.trans[r] / 1000.0f << "f, // " << (r == 0 ? "tx" : (r == 1 ? "ty" : "tz")) << std::endl;
        }
        std::cout << "    0.0f, 0.0f, 0.0f, 1.0f);" << std::endl;
    }
    else {
        std::cout << "    // ⚠️ 读取失败，参数全为0，请检查连接" << std::endl;
    }
}

int main() {
    ob::Context ctx;
    ctx.setLoggerSeverity(OB_LOG_SEVERITY_ERROR);
    auto devList = ctx.queryDeviceList();

    if (devList->deviceCount() == 0) {
        std::cerr << "❌ 未找到设备！" << std::endl;
        return -1;
    }

    std::cout << ">>> 正在连接 " << devList->deviceCount() << " 台设备..." << std::endl;

    for (uint32_t i = 0; i < devList->deviceCount(); i++) {
        try {
            auto dev = devList->getDevice(i);
            std::string sn = dev->getDeviceInfo()->serialNumber();

            // 1. 创建 Pipeline
            ob::Pipeline pipe(dev);
            auto config = std::make_shared<ob::Config>();

            // 2. 必须显式请求 640x576 分辨率 (因为内参随分辨率变化)
            // 参考您上传的 PostProcessing.cpp 写法
            try {
                auto profiles = pipe.getStreamProfileList(OB_SENSOR_DEPTH);
                auto profile = profiles->getVideoStreamProfile(640, 576, OB_FORMAT_ANY, 30);
                config->enableStream(profile);
            }
            catch (...) {
                std::cerr << "⚠️ 设备 " << sn << " 不支持 640x576，尝试默认分辨率..." << std::endl;
                config->enableStream(pipe.getStreamProfileList(OB_SENSOR_DEPTH)->getProfile(OB_PROFILE_DEFAULT));
            }

            // 3. 【关键】启动流！不启动读不到参数！
            pipe.start(config);

            // 4. 等待几帧数据，让相机内部状态稳定
            // 参考 CommonUsages.cpp，需要 wait 几次
            float scale = 1.0f;
            for (int k = 0; k < 10; k++) {
                auto frames = pipe.waitForFrames(100);
                if (frames && frames->depthFrame()) {
                    scale = frames->depthFrame()->getValueScale();
                }
            }

            // 5. 【关键】现在读取参数，肯定有值了
            OBCameraParam param = pipe.getCameraParam();

            // 打印
            printCodeFormat(sn, param, scale);

            // 6. 停止
            pipe.stop();

        }
        catch (ob::Error& e) {
            std::cerr << "设备 " << i << " 错误: " << e.getMessage() << std::endl;
        }
    }

    std::cout << "\n✅ 完成。请把上面生成的代码发给我，或者填入 PostProcess.cpp" << std::endl;
    std::cin.get();
    return 0;
}