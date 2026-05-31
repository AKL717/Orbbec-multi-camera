#include "RealtimeCaptureWorker.h"

#include "CloudFilter.h"

#include <k4a/k4a.h>

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QMutexLocker>
#include <QTextStream>
#include <QVector3D>

#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <thread>
#include <vector>

namespace {

constexpr const char* kMasterSn = "CL87B53001A";

struct CameraRuntime {
    k4a_device_t device = nullptr;
    k4a_transformation_t transform = nullptr;
    k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
    QString serial;
    QColor color;
};

using Mat4 = std::array<float, 16>;

Mat4 identityMat() {
    return {1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f};
}

QVector3D applyMat(const Mat4& m, const QVector3D& p) {
    return QVector3D(
        m[0] * p.x() + m[1] * p.y() + m[2] * p.z() + m[3],
        m[4] * p.x() + m[5] * p.y() + m[6] * p.z() + m[7],
        m[8] * p.x() + m[9] * p.y() + m[10] * p.z() + m[11]);
}

QString findTransformFile() {
    const QString exeDir = QCoreApplication::applicationDirPath();
    const QStringList candidates = {
        exeDir + "/rotated_new.txt",
        QDir::currentPath() + "/rotated_new.txt",
        "E:/Orbbec/OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release/Example/bin/rotated_new.txt",
        "C:/Users/Guadalajara/Desktop/rotated_new.txt"
    };
    for(const QString& path : candidates) {
        if(QFile::exists(path)) {
            return path;
        }
    }
    return {};
}

std::map<QString, Mat4> loadTransforms(QString* usedPath) {
    std::map<QString, Mat4> transforms;
    const QString path = findTransformFile();
    if(usedPath) {
        *usedPath = path;
    }
    if(path.isEmpty()) {
        return transforms;
    }

    QFile file(path);
    if(!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return transforms;
    }

    QTextStream in(&file);
    while(!in.atEnd()) {
        QString serial = in.readLine().trimmed();
        if(serial.isEmpty() || serial.startsWith('#')) {
            continue;
        }

        Mat4 mat = identityMat();
        bool ok = true;
        for(int r = 0; r < 4; ++r) {
            if(in.atEnd()) {
                ok = false;
                break;
            }
            const QStringList values = in.readLine().simplified().split(' ', Qt::SkipEmptyParts);
            if(values.size() < 4) {
                ok = false;
                break;
            }
            for(int c = 0; c < 4; ++c) {
                mat[r * 4 + c] = values[c].toFloat(&ok);
                if(!ok) {
                    break;
                }
            }
        }
        if(ok) {
            transforms[serial] = mat;
        }
    }
    return transforms;
}

QString serialForDevice(k4a_device_t device) {
    size_t size = 0;
    if(k4a_device_get_serialnum(device, nullptr, &size) != K4A_BUFFER_RESULT_TOO_SMALL || size == 0) {
        return {};
    }
    QByteArray buffer(static_cast<int>(size), '\0');
    if(k4a_device_get_serialnum(device, buffer.data(), &size) != K4A_BUFFER_RESULT_SUCCEEDED) {
        return {};
    }
    return QString::fromLatin1(buffer.constData());
}

void releaseCamera(CameraRuntime& camera) {
    if(camera.transform) {
        k4a_transformation_destroy(camera.transform);
        camera.transform = nullptr;
    }
    if(camera.device) {
        k4a_device_stop_cameras(camera.device);
        k4a_device_close(camera.device);
        camera.device = nullptr;
    }
}

std::vector<PointXYZRGB> pointsFromDepth(k4a_image_t depth,
                                         k4a_transformation_t transform,
                                         const Mat4& world,
                                         const QColor& color,
                                         std::size_t budget) {
    std::vector<PointXYZRGB> points;
    if(!depth || !transform || budget == 0) {
        return points;
    }

    const int width = k4a_image_get_width_pixels(depth);
    const int height = k4a_image_get_height_pixels(depth);
    k4a_image_t xyz = nullptr;
    if(k4a_image_create(K4A_IMAGE_FORMAT_CUSTOM,
                        width,
                        height,
                        width * 3 * static_cast<int>(sizeof(int16_t)),
                        &xyz) != K4A_RESULT_SUCCEEDED) {
        return points;
    }

    if(k4a_transformation_depth_image_to_point_cloud(transform, depth, K4A_CALIBRATION_TYPE_DEPTH, xyz) != K4A_RESULT_SUCCEEDED) {
        k4a_image_release(xyz);
        return points;
    }

    const int total = width * height;
    const int stride = std::max(1, static_cast<int>(std::ceil(static_cast<double>(total) / static_cast<double>(budget))));
    auto* raw = reinterpret_cast<int16_t*>(k4a_image_get_buffer(xyz));
    points.reserve(std::min<std::size_t>(budget, static_cast<std::size_t>(total)));

    for(int i = 0; i < total; i += stride) {
        const float x = raw[i * 3 + 0] * 0.001f;
        const float y = raw[i * 3 + 1] * 0.001f;
        const float z = raw[i * 3 + 2] * 0.001f;
        if(z <= 0.05f || z > 6.0f || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            continue;
        }

        const QVector3D p = applyMat(world, QVector3D(x, y, z));
        points.push_back({p.x(), p.y(), p.z(), color});
    }

    k4a_image_release(xyz);
    return points;
}

} // namespace

RealtimeCaptureWorker::RealtimeCaptureWorker(QObject* parent)
    : QThread(parent) {
}

RealtimeCaptureWorker::~RealtimeCaptureWorker() {
    requestStop();
    wait(4000);
}

QStringList RealtimeCaptureWorker::scanDeviceSerials() {
    QStringList serials;
    const uint32_t count = k4a_device_get_installed_count();
    for(uint32_t i = 0; i < count; ++i) {
        k4a_device_t device = nullptr;
        if(k4a_device_open(i, &device) != K4A_RESULT_SUCCEEDED) {
            serials << QString("[%1] open failed").arg(i);
            continue;
        }
        serials << QString("[%1] %2").arg(i).arg(serialForDevice(device));
        k4a_device_close(device);
    }
    return serials;
}

void RealtimeCaptureWorker::requestStop() {
    stopRequested_.store(true);
}

void RealtimeCaptureWorker::setApplyTransforms(bool enabled) {
    applyTransforms_ = enabled;
}

void RealtimeCaptureWorker::setMaxPoints(int maxPoints) {
    maxPoints_ = std::max(10000, maxPoints);
}

void RealtimeCaptureWorker::setFilterConfig(const FilterConfig& config) {
    QMutexLocker locker(&filterMutex_);
    filterConfig_ = config;
}

void RealtimeCaptureWorker::run() {
    stopRequested_.store(false);

    QString transformPath;
    const auto transforms = loadTransforms(&transformPath);
    if(transformPath.isEmpty()) {
        emit logMessage("No rotated_new.txt found. Showing local camera coordinates.");
    } else {
        emit logMessage(QString("Loaded transforms: %1").arg(transformPath));
    }

    const uint32_t installed = k4a_device_get_installed_count();
    if(installed == 0) {
        emit logMessage("No K4A/Orbbec cameras found.");
        return;
    }

    const int cameraCount = static_cast<int>(std::min<uint32_t>(installed, 5));
    std::vector<CameraRuntime> cameras(static_cast<std::size_t>(cameraCount));
    const QList<QColor> palette = {
        QColor(255, 110, 110), QColor(110, 220, 145), QColor(110, 165, 255),
        QColor(255, 206, 90), QColor(210, 130, 255)
    };

    int masterIndex = -1;
    for(int i = 0; i < cameraCount; ++i) {
        CameraRuntime& camera = cameras[static_cast<std::size_t>(i)];
        if(k4a_device_open(static_cast<uint32_t>(i), &camera.device) != K4A_RESULT_SUCCEEDED) {
            emit logMessage(QString("Open camera %1 failed.").arg(i));
            return;
        }
        camera.serial = serialForDevice(camera.device);
        camera.color = palette[i % palette.size()];
        if(camera.serial == kMasterSn) {
            masterIndex = i;
        }
        emit logMessage(QString("Camera [%1] %2 opened.").arg(i).arg(camera.serial));
    }

    if(masterIndex < 0) {
        masterIndex = 0;
    }

    for(int i = 0; i < cameraCount; ++i) {
        CameraRuntime& camera = cameras[static_cast<std::size_t>(i)];
        camera.config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
        camera.config.depth_mode = K4A_DEPTH_MODE_NFOV_UNBINNED;
        camera.config.camera_fps = K4A_FRAMES_PER_SECOND_30;
        camera.config.synchronized_images_only = false;
        camera.config.wired_sync_mode = K4A_WIRED_SYNC_MODE_STANDALONE;
        camera.config.depth_delay_off_color_usec = 0;
        // Live preview favors robustness over hardware sync; standalone mode requires delay=0.
        camera.config.subordinate_delay_off_master_usec = 0;
    }

    for(int i = 0; i < cameraCount; ++i) {
        CameraRuntime& camera = cameras[static_cast<std::size_t>(i)];
        if(k4a_device_start_cameras(camera.device, &camera.config) != K4A_RESULT_SUCCEEDED) {
            emit logMessage(QString("Start camera %1 failed.").arg(camera.serial));
            for(CameraRuntime& c : cameras) {
                releaseCamera(c);
            }
            return;
        }

        k4a_calibration_t calibration;
        if(k4a_device_get_calibration(camera.device, camera.config.depth_mode, camera.config.color_resolution, &calibration) != K4A_RESULT_SUCCEEDED) {
            emit logMessage(QString("Get calibration failed: %1").arg(camera.serial));
            for(CameraRuntime& c : cameras) {
                releaseCamera(c);
            }
            return;
        }
        camera.transform = k4a_transformation_create(&calibration);
        emit logMessage(QString("Streaming depth: %1").arg(camera.serial));
    }

    std::vector<std::vector<PointXYZRGB>> latestPerCamera(static_cast<std::size_t>(cameraCount));
    auto lastEmit = std::chrono::steady_clock::now();
    while(!stopRequested_.load()) {
        FilterConfig filterSnapshot;
        {
            QMutexLocker locker(&filterMutex_);
            filterSnapshot = filterConfig_;
        }

        const std::size_t perCameraBudget = static_cast<std::size_t>(std::max(10000, maxPoints_ / std::max(1, cameraCount)));
        for(int cameraIndex = 0; cameraIndex < cameraCount; ++cameraIndex) {
            CameraRuntime& camera = cameras[static_cast<std::size_t>(cameraIndex)];
            k4a_capture_t capture = nullptr;
            const k4a_wait_result_t wait = k4a_device_get_capture(camera.device, &capture, 1);
            if(wait != K4A_WAIT_RESULT_SUCCEEDED || !capture) {
                continue;
            }

            k4a_image_t depth = k4a_capture_get_depth_image(capture);
            if(depth) {
                Mat4 world = identityMat();
                if(applyTransforms_) {
                    const auto it = transforms.find(camera.serial);
                    if(it != transforms.end()) {
                        world = it->second;
                    }
                }
                latestPerCamera[static_cast<std::size_t>(cameraIndex)] =
                    pointsFromDepth(depth, camera.transform, world, camera.color, perCameraBudget);
                k4a_image_release(depth);
            }
            k4a_capture_release(capture);
        }

        const auto now = std::chrono::steady_clock::now();
        if(std::chrono::duration_cast<std::chrono::milliseconds>(now - lastEmit).count() >= 66) {
            lastEmit = now;

            PointCloud merged;
            merged.sourcePath = "live";
            std::size_t total = 0;
            for(const auto& points : latestPerCamera) {
                total += points.size();
            }
            if(total == 0) {
                continue;
            }
            merged.points.reserve(total);
            for(const auto& points : latestPerCamera) {
                merged.points.insert(merged.points.end(), points.begin(), points.end());
            }
            merged = applyPreviewFilter(merged, filterSnapshot);
            if(merged.points.empty()) {
                continue;
            }
            emit cloudReady(std::move(merged));
        }

        QThread::msleep(1);
    }

    for(CameraRuntime& camera : cameras) {
        releaseCamera(camera);
    }
    emit logMessage("Live preview stopped.");
}
