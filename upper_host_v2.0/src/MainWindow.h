#pragma once

#include "PointCloudTypes.h"

#include <QMainWindow>

class QLabel;
class QCheckBox;
class QDoubleSpinBox;
class QPushButton;
class QSpinBox;
class QTextEdit;
class PointCloudView;
class RealtimeCaptureWorker;

class MainWindow : public QMainWindow {
public:
    explicit MainWindow(QWidget* parent = nullptr);

private:
    QWidget* createLeftPanel();
    QWidget* createRightPanel();
    void loadPointCloud();
    void scanCameras();
    void startLivePreview();
    void stopLivePreview();
    void togglePreviewFilter();
    void pushFilterConfigToWorker();
    void refreshOfflineDisplay();
    void savePickingList();
    void runOfflineIcp();
    void appendLog(const QString& message);
    FilterConfig currentFilterConfig() const;

    PointCloudView* view_ = nullptr;
    QTextEdit* log_ = nullptr;
    QLabel* fileLabel_ = nullptr;
    QLabel* pointCountLabel_ = nullptr;
    QLabel* deviceLabel_ = nullptr;
    QPushButton* scanButton_ = nullptr;
    QPushButton* startButton_ = nullptr;
    QPushButton* stopButton_ = nullptr;
    QCheckBox* applyTransformsBox_ = nullptr;
    QSpinBox* maxPointsBox_ = nullptr;
    QDoubleSpinBox* xMinSpin_ = nullptr;
    QDoubleSpinBox* xMaxSpin_ = nullptr;
    QDoubleSpinBox* yMinSpin_ = nullptr;
    QDoubleSpinBox* yMaxSpin_ = nullptr;
    QDoubleSpinBox* zMaxSpin_ = nullptr;
    QDoubleSpinBox* sparseVoxelSpin_ = nullptr;
    QDoubleSpinBox* edgeFlapRadiusSpin_ = nullptr;
    QDoubleSpinBox* sorStddevSpin_ = nullptr;
    QSpinBox* sorMeanKSpin_ = nullptr;
    QPushButton* previewFilterButton_ = nullptr;
    QPushButton* savePickingButton_ = nullptr;
    QPushButton* runIcpButton_ = nullptr;
    RealtimeCaptureWorker* liveWorker_ = nullptr;
    PointCloud offlineRawCloud_;
    bool hasOfflineRawCloud_ = false;
    bool previewFilterEnabled_ = false;
};
