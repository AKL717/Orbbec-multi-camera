#pragma once

#include "PointCloudTypes.h"

#include <QMutex>
#include <QThread>

#include <atomic>

class RealtimeCaptureWorker : public QThread {
    Q_OBJECT

public:
    explicit RealtimeCaptureWorker(QObject* parent = nullptr);
    ~RealtimeCaptureWorker() override;

    static QStringList scanDeviceSerials();

    void requestStop();
    void setApplyTransforms(bool enabled);
    void setMaxPoints(int maxPoints);
    void setFilterConfig(const FilterConfig& config);

signals:
    void cloudReady(PointCloud cloud);
    void logMessage(QString message);

protected:
    void run() override;

private:
    std::atomic_bool stopRequested_{false};
    QMutex filterMutex_;
    FilterConfig filterConfig_;
    bool applyTransforms_ = true;
    int maxPoints_ = 140000;
};
