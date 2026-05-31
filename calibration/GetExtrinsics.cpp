/**
 * Orbbec Femto Bolt - Get Extrinsics Tool
 * Read D2C (Depth to Color) physical offset from device
 */

#include "libobsensor/ObSensor.hpp"
#include "libobsensor/hpp/Error.hpp"
#include <iostream>
#include <iomanip>
#include <vector>

void printMat(const std::string& name, const OBExtrinsic& ext) {
    std::cout << "// " << name << " Internal D2C Matrix" << std::endl;
    std::cout << "cv::Mat " << name << "_D2C = (cv::Mat_<float>(4, 4) << " << std::fixed << std::setprecision(6) << std::endl;

    for (int r = 0; r < 3; r++) {
        std::cout << "    ";
        for (int c = 0; c < 3; c++) std::cout << ext.rot[r * 3 + c] << "f, ";
        std::cout << ext.trans[r] / 1000.0f << "f, // T" << (r == 0 ? "x" : r == 1 ? "y" : "z") << std::endl;
    }
    std::cout << "    0.0f, 0.0f, 0.0f, 1.0f);" << std::endl << std::endl;
}

int main() {
    ob::Context ctx;
    auto devList = ctx.queryDeviceList();

    if (devList->deviceCount() == 0) {
        std::cerr << "[ERROR] No device found!" << std::endl;
        return -1;
    }

    std::cout << ">>> Reading extrinsics from " << devList->deviceCount() << " devices..." << std::endl;

    for (uint32_t i = 0; i < devList->deviceCount(); i++) {
        try {
            auto dev = devList->getDevice(i);
            std::string sn = dev->getDeviceInfo()->serialNumber();

            // Use Pipeline to get CameraParam (Compatible with all SDK versions)
            ob::Pipeline pipe(dev);
            OBCameraParam cameraParam = pipe.getCameraParam();

            // Get Depth -> Color extrinsic
            OBExtrinsic d2c = cameraParam.transform;

            std::string varName;
            if (sn == "CL87B53001A") varName = "Master";
            else if (sn == "CL87B53003Z") varName = "Slave1";
            else if (sn == "CL87B53003T") varName = "Slave2";
            else varName = "Dev_" + sn;

            printMat(varName, d2c);

        }
        catch (ob::Error& e) {
            std::cerr << "[WARN] Failed to read device " << i << ": " << e.getMessage() << std::endl;
        }
    }

    std::cout << "[SUCCESS] Done. Please copy the matrices above." << std::endl;
    std::cin.get();
    return 0;
}