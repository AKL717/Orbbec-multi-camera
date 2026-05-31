#pragma once

#include "PointCloudTypes.h"

#include <QMatrix4x4>
#include <QOpenGLBuffer>
#include <QOpenGLFunctions>
#include <QOpenGLShaderProgram>
#include <QOpenGLVertexArrayObject>
#include <QOpenGLWidget>
#include <QPoint>
#include <QPointF>
#include <QVector3D>

class PointCloudView : public QOpenGLWidget, protected QOpenGLFunctions {
public:
    explicit PointCloudView(QWidget* parent = nullptr);
    ~PointCloudView() override;

    void setCloud(PointCloud cloud);
    void clearCloud();
    void resetView();

protected:
    void initializeGL() override;
    void paintGL() override;
    void resizeGL(int width, int height) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;

private:
    struct GpuPoint {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float r = 1.0f;
        float g = 1.0f;
        float b = 1.0f;
    };

    void updateBounds();
    void rebuildGpuPoints();
    void uploadGpuPoints();
    QMatrix4x4 viewProjectionMatrix() const;
    QVector3D cameraEye(float distance) const;
    QVector3D cameraRight() const;
    QVector3D cameraUp() const;
    void setAxisView(int axis, bool positive);

    PointCloud cloud_;
    std::vector<GpuPoint> gpuPoints_;
    QVector3D center_ = QVector3D(0.0f, 0.0f, 0.0f);
    QVector3D pan_ = QVector3D(0.0f, 0.0f, 0.0f);
    float radius_ = 1.0f;
    float yawDeg_ = 38.0f;
    float pitchDeg_ = 24.0f;
    float zoom_ = 1.0f;
    QVector3D viewUp_ = QVector3D(0.0f, 0.0f, 1.0f);
    QPoint lastMouse_;

    QOpenGLShaderProgram program_;
    QOpenGLBuffer pointBuffer_ = QOpenGLBuffer(QOpenGLBuffer::VertexBuffer);
    QOpenGLVertexArrayObject vao_;
    bool glReady_ = false;
    bool pendingUpload_ = false;
    int uploadedPointCount_ = 0;
};
