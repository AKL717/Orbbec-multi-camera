#include "MainWindow.h"

#include "CloudFilter.h"
#include "PcdLoader.h"
#include "PointCloudView.h"
#include "RealtimeCaptureWorker.h"

#include <QCheckBox>
#include <QDateTime>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QFileInfo>
#include <QLineEdit>
#include <QProcess>
#include <QPushButton>
#include <QSplitter>
#include <QSpinBox>
#include <QTextEdit>
#include <QVBoxLayout>

#include <QCoreApplication>
#include <QFile>
#include <QTextStream>

#include <algorithm>

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent) {
    setWindowTitle("Orbbec Upper Host - Route A Prototype");
    resize(1320, 820);

    view_ = new PointCloudView(this);

    auto* splitter = new QSplitter(Qt::Horizontal, this);
    splitter->addWidget(createLeftPanel());
    splitter->addWidget(view_);
    splitter->addWidget(createRightPanel());
    splitter->setStretchFactor(0, 0);
    splitter->setStretchFactor(1, 1);
    splitter->setStretchFactor(2, 0);
    setCentralWidget(splitter);

    appendLog("Upper host prototype started. Existing capture/ICP source files are not touched.");
}

QWidget* MainWindow::createLeftPanel() {
    auto* panel = new QWidget(this);
    panel->setMinimumWidth(285);
    auto* layout = new QVBoxLayout(panel);

    auto* deviceGroup = new QGroupBox("Device / Session", panel);
    auto* deviceLayout = new QVBoxLayout(deviceGroup);

    scanButton_ = new QPushButton("Scan Cameras", deviceGroup);
    startButton_ = new QPushButton("Start Live Depth Cloud", deviceGroup);
    stopButton_ = new QPushButton("Stop Live", deviceGroup);
    stopButton_->setEnabled(false);
    applyTransformsBox_ = new QCheckBox("Apply rotated_new.txt transforms", deviceGroup);
    applyTransformsBox_->setChecked(true);
    maxPointsBox_ = new QSpinBox(deviceGroup);
    maxPointsBox_->setRange(20000, 500000);
    maxPointsBox_->setSingleStep(20000);
    maxPointsBox_->setValue(60000);
    deviceLabel_ = new QLabel("No scan yet", deviceGroup);
    deviceLabel_->setWordWrap(true);

    connect(scanButton_, &QPushButton::clicked, this, [this]() { scanCameras(); });
    connect(startButton_, &QPushButton::clicked, this, [this]() { startLivePreview(); });
    connect(stopButton_, &QPushButton::clicked, this, [this]() { stopLivePreview(); });

    auto* maxPointLayout = new QFormLayout();
    maxPointLayout->addRow("Max live points", maxPointsBox_);

    deviceLayout->addWidget(scanButton_);
    deviceLayout->addWidget(startButton_);
    deviceLayout->addWidget(stopButton_);
    deviceLayout->addWidget(applyTransformsBox_);
    deviceLayout->addLayout(maxPointLayout);
    deviceLayout->addSpacing(8);
    deviceLayout->addWidget(deviceLabel_);

    auto* offlineGroup = new QGroupBox("Offline Point Cloud", panel);
    auto* offlineLayout = new QVBoxLayout(offlineGroup);
    auto* loadButton = new QPushButton("Load PCD...", offlineGroup);
    auto* resetButton = new QPushButton("Reset View", offlineGroup);
    fileLabel_ = new QLabel("No file loaded", offlineGroup);
    fileLabel_->setWordWrap(true);
    pointCountLabel_ = new QLabel("Points: 0", offlineGroup);

    connect(loadButton, &QPushButton::clicked, this, [this]() { loadPointCloud(); });
    connect(resetButton, &QPushButton::clicked, view_, &PointCloudView::resetView);

    offlineLayout->addWidget(loadButton);
    offlineLayout->addWidget(resetButton);
    offlineLayout->addSpacing(8);
    offlineLayout->addWidget(fileLabel_);
    offlineLayout->addWidget(pointCountLabel_);

    log_ = new QTextEdit(panel);
    log_->setReadOnly(true);
    log_->setMinimumHeight(260);

    layout->addWidget(deviceGroup);
    layout->addWidget(offlineGroup);
    layout->addWidget(new QLabel("Log", panel));
    layout->addWidget(log_, 1);

    return panel;
}

QWidget* MainWindow::createRightPanel() {
    auto* panel = new QWidget(this);
    panel->setMinimumWidth(315);
    auto* layout = new QVBoxLayout(panel);

    auto* cropGroup = new QGroupBox("Crop / Picking Preview", panel);
    auto* cropLayout = new QFormLayout(cropGroup);

    const auto addSpin = [&](double min, double max, double value) {
        auto* spin = new QDoubleSpinBox(cropGroup);
        spin->setRange(min, max);
        spin->setValue(value);
        spin->setDecimals(4);
        spin->setSingleStep(0.01);
        return spin;
    };

    xMinSpin_ = addSpin(-5.0, 5.0, -1.0);
    xMaxSpin_ = addSpin(-5.0, 5.0, 1.0);
    yMinSpin_ = addSpin(-5.0, 5.0, -1.0);
    yMaxSpin_ = addSpin(-5.0, 5.0, 1.0);
    zMaxSpin_ = addSpin(-1.0, 5.0, 0.8);
    cropLayout->addRow("X min", xMinSpin_);
    cropLayout->addRow("X max", xMaxSpin_);
    cropLayout->addRow("Y min", yMinSpin_);
    cropLayout->addRow("Y max", yMaxSpin_);
    cropLayout->addRow("Z max", zMaxSpin_);

    auto* filterGroup = new QGroupBox("Filter Pipeline", panel);
    auto* filterLayout = new QFormLayout(filterGroup);
    sparseVoxelSpin_ = addSpin(0.001, 0.05, 0.010);
    edgeFlapRadiusSpin_ = addSpin(0.001, 0.20, 0.040);
    sorMeanKSpin_ = new QSpinBox(filterGroup);
    sorMeanKSpin_->setRange(1, 80);
    sorMeanKSpin_->setValue(16);
    sorStddevSpin_ = addSpin(0.1, 5.0, 1.0);
    filterLayout->addRow("Sparse voxel (m)", sparseVoxelSpin_);
    filterLayout->addRow("Edge flap radius (m)", edgeFlapRadiusSpin_);
    filterLayout->addRow("SOR mean K", sorMeanKSpin_);
    filterLayout->addRow("SOR stddev", sorStddevSpin_);

    auto* actionGroup = new QGroupBox("Actions", panel);
    auto* actionLayout = new QVBoxLayout(actionGroup);
    previewFilterButton_ = new QPushButton("Preview Filter: OFF", actionGroup);
    previewFilterButton_->setCheckable(true);
    savePickingButton_ = new QPushButton("Save Picking List", actionGroup);
    runIcpButton_ = new QPushButton("Run Offline ICP", actionGroup);

    connect(previewFilterButton_, &QPushButton::clicked, this, [this]() { togglePreviewFilter(); });
    connect(savePickingButton_, &QPushButton::clicked, this, [this]() { savePickingList(); });
    connect(runIcpButton_, &QPushButton::clicked, this, [this]() { runOfflineIcp(); });

    const auto connectFilterSpin = [&](auto* spin) {
        connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this]() {
            pushFilterConfigToWorker();
            refreshOfflineDisplay();
        });
    };
    connectFilterSpin(xMinSpin_);
    connectFilterSpin(xMaxSpin_);
    connectFilterSpin(yMinSpin_);
    connectFilterSpin(yMaxSpin_);
    connectFilterSpin(zMaxSpin_);
    connectFilterSpin(sparseVoxelSpin_);
    connectFilterSpin(edgeFlapRadiusSpin_);
    connectFilterSpin(sorStddevSpin_);
    connect(sorMeanKSpin_, qOverload<int>(&QSpinBox::valueChanged), this, [this]() {
        pushFilterConfigToWorker();
        refreshOfflineDisplay();
    });

    actionLayout->addWidget(previewFilterButton_);
    actionLayout->addWidget(savePickingButton_);
    actionLayout->addWidget(runIcpButton_);

    layout->addWidget(cropGroup);
    layout->addWidget(filterGroup);
    layout->addWidget(actionGroup);
    layout->addStretch(1);

    return panel;
}

void MainWindow::loadPointCloud() {
    if(liveWorker_) {
        appendLog("Stop live preview before loading an offline PCD.");
        return;
    }

    const QString filePath = QFileDialog::getOpenFileName(this, "Load PCD", "E:/Orbbec", "Point Cloud (*.pcd)");
    if(filePath.isEmpty()) {
        return;
    }

    try {
        PointCloud cloud = PcdLoader::load(filePath);
        const std::size_t count = cloud.points.size();
        offlineRawCloud_ = std::move(cloud);
        hasOfflineRawCloud_ = true;
        fileLabel_->setText(filePath);
        refreshOfflineDisplay();
        appendLog(QString("Loaded PCD: %1 (%2 points)").arg(filePath).arg(count));
    } catch(const std::exception& ex) {
        appendLog(QString("Load failed: %1").arg(ex.what()));
    }
}

void MainWindow::scanCameras() {
    const QStringList serials = RealtimeCaptureWorker::scanDeviceSerials();
    if(serials.isEmpty()) {
        deviceLabel_->setText("No cameras found");
        appendLog("Scan complete: no cameras found.");
        return;
    }

    deviceLabel_->setText(serials.join("\n"));
    appendLog(QString("Scan complete: %1 camera(s).").arg(serials.size()));
}

void MainWindow::startLivePreview() {
    if(liveWorker_) {
        appendLog("Live preview is already running.");
        return;
    }

    liveWorker_ = new RealtimeCaptureWorker(this);
    liveWorker_->setApplyTransforms(applyTransformsBox_->isChecked());
    liveWorker_->setMaxPoints(maxPointsBox_->value());
    liveWorker_->setFilterConfig(currentFilterConfig());

    connect(liveWorker_, &RealtimeCaptureWorker::cloudReady, this, [this](const PointCloud& cloud) {
        const std::size_t count = cloud.points.size();
        view_->setCloud(cloud);
        fileLabel_->setText("Live depth stream");
        pointCountLabel_->setText(QString("Points: %1").arg(count));
    });
    connect(liveWorker_, &RealtimeCaptureWorker::logMessage, this, [this](const QString& message) {
        appendLog(message);
    });
    connect(liveWorker_, &QThread::finished, this, [this]() {
        liveWorker_->deleteLater();
        liveWorker_ = nullptr;
        scanButton_->setEnabled(true);
        startButton_->setEnabled(true);
        stopButton_->setEnabled(false);
        applyTransformsBox_->setEnabled(true);
        maxPointsBox_->setEnabled(true);
        pushFilterConfigToWorker();
    });

    scanButton_->setEnabled(false);
    startButton_->setEnabled(false);
    stopButton_->setEnabled(true);
    applyTransformsBox_->setEnabled(false);
    maxPointsBox_->setEnabled(false);
    appendLog("Starting live depth point cloud preview...");
    liveWorker_->start();
}

void MainWindow::stopLivePreview() {
    if(!liveWorker_) {
        return;
    }
    appendLog("Stopping live preview...");
    liveWorker_->requestStop();
}

void MainWindow::togglePreviewFilter() {
    previewFilterEnabled_ = previewFilterButton_->isChecked();
    previewFilterButton_->setText(previewFilterEnabled_ ? "Preview Filter: ON" : "Preview Filter: OFF");
    pushFilterConfigToWorker();
    refreshOfflineDisplay();
    appendLog(previewFilterEnabled_
                  ? "Preview filter enabled: Crop + Sparse voxel are applied."
                  : "Preview filter disabled.");
}

FilterConfig MainWindow::currentFilterConfig() const {
    FilterConfig config;
    config.enabled = previewFilterEnabled_;
    config.xMin = static_cast<float>(xMinSpin_->value());
    config.xMax = static_cast<float>(xMaxSpin_->value());
    config.yMin = static_cast<float>(yMinSpin_->value());
    config.yMax = static_cast<float>(yMaxSpin_->value());
    config.zMax = static_cast<float>(zMaxSpin_->value());
    config.sparseVoxel = static_cast<float>(sparseVoxelSpin_->value());
    config.edgeFlapRadius = static_cast<float>(edgeFlapRadiusSpin_->value());
    config.sorMeanK = sorMeanKSpin_->value();
    config.sorStddev = static_cast<float>(sorStddevSpin_->value());
    return config;
}

void MainWindow::pushFilterConfigToWorker() {
    if(liveWorker_) {
        liveWorker_->setFilterConfig(currentFilterConfig());
    }
}

void MainWindow::refreshOfflineDisplay() {
    if(!hasOfflineRawCloud_ || liveWorker_) {
        return;
    }

    PointCloud display = applyPreviewFilter(offlineRawCloud_, currentFilterConfig());
    const std::size_t count = display.points.size();
    view_->setCloud(std::move(display));
    pointCountLabel_->setText(QString("Points: %1").arg(count));
}

void MainWindow::savePickingList() {
    const QString defaultPath = QCoreApplication::applicationDirPath() + "/picking_list.txt";
    const QString path = QFileDialog::getSaveFileName(this, "Save Picking List", defaultPath, "Picking List (*.txt)");
    if(path.isEmpty()) {
        return;
    }

    const FilterConfig config = currentFilterConfig();
    const float xMin = std::min(config.xMin, config.xMax);
    const float xMax = std::max(config.xMin, config.xMax);
    const float yMin = std::min(config.yMin, config.yMax);
    const float yMax = std::max(config.yMin, config.yMax);
    const float xMid = (xMin + xMax) * 0.5f;
    const float yMid = (yMin + yMax) * 0.5f;

    QFile file(path);
    if(!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        appendLog(QString("Failed to save picking list: %1").arg(path));
        return;
    }

    QTextStream out(&file);
    out.setRealNumberNotation(QTextStream::FixedNotation);
    out.setRealNumberPrecision(9);
    out << "Point #0," << xMax << "," << yMid << ",0\n";
    out << "Point #1," << xMin << "," << yMid << ",0\n";
    out << "Point #2," << xMid << "," << yMax << ",0\n";
    out << "Point #3," << xMid << "," << yMin << ",0\n";
    out << "Point #4," << xMid << "," << yMid << "," << config.zMax << "\n";
    appendLog(QString("Saved picking list: %1").arg(path));
}

void MainWindow::runOfflineIcp() {
    const QString exePath = "E:/Orbbec/OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release/Example/bin/K4AOfflineICPProcess.exe";
    if(!QFile::exists(exePath)) {
        appendLog(QString("Offline ICP exe not found: %1").arg(exePath));
        return;
    }

    const QString captureDir = QFileDialog::getExistingDirectory(
        this,
        "Select capture directory",
        "E:/Orbbec/OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release/Example/bin/data");
    if(captureDir.isEmpty()) {
        return;
    }

    bool ok = false;
    const QString frame = QInputDialog::getText(this, "Frame index", "Frame:", QLineEdit::Normal, "00000", &ok);
    if(!ok || frame.trimmed().isEmpty()) {
        return;
    }

    const bool started = QProcess::startDetached(exePath, {captureDir, frame.trimmed()}, QFileInfo(exePath).absolutePath());
    appendLog(started
                  ? QString("Started Offline ICP: %1 %2").arg(captureDir, frame.trimmed())
                  : "Failed to start Offline ICP.");
}

void MainWindow::appendLog(const QString& message) {
    if(!log_) {
        return;
    }
    const QString stamp = QDateTime::currentDateTime().toString("HH:mm:ss");
    log_->append(QString("[%1] %2").arg(stamp, message));
}
