#include "PointCloudView.h"

#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr float kPi = 3.14159265358979323846f;

float degToRad(float degrees) {
    return degrees * kPi / 180.0f;
}

float colorChannel(int value) {
    return static_cast<float>(std::clamp(value, 0, 255)) / 255.0f;
}
} // namespace

PointCloudView::PointCloudView(QWidget* parent)
    : QOpenGLWidget(parent) {
    setMinimumSize(720, 520);
    setFocusPolicy(Qt::StrongFocus);
}

PointCloudView::~PointCloudView() {
    makeCurrent();
    pointBuffer_.destroy();
    vao_.destroy();
    doneCurrent();
}

void PointCloudView::setCloud(PointCloud cloud) {
    cloud_ = std::move(cloud);
    updateBounds();
    rebuildGpuPoints();
    pendingUpload_ = true;
    update();
}

void PointCloudView::clearCloud() {
    cloud_.points.clear();
    gpuPoints_.clear();
    uploadedPointCount_ = 0;
    pendingUpload_ = true;
    updateBounds();
    update();
}

void PointCloudView::resetView() {
    yawDeg_ = 38.0f;
    pitchDeg_ = 24.0f;
    zoom_ = 1.0f;
    pan_ = QVector3D(0.0f, 0.0f, 0.0f);
    viewUp_ = QVector3D(0.0f, 0.0f, 1.0f);
    update();
}

void PointCloudView::initializeGL() {
    initializeOpenGLFunctions();
    glReady_ = true;

    glClearColor(0.035f, 0.045f, 0.060f, 1.0f);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);

    const char* vertexShader = R"(
        #version 330 core
        layout(location = 0) in vec3 inPos;
        layout(location = 1) in vec3 inColor;
        uniform mat4 uMvp;
        uniform float uPointSize;
        out vec3 vColor;
        void main() {
            gl_Position = uMvp * vec4(inPos, 1.0);
            gl_PointSize = uPointSize;
            vColor = inColor;
        }
    )";

    const char* fragmentShader = R"(
        #version 330 core
        in vec3 vColor;
        out vec4 fragColor;
        void main() {
            fragColor = vec4(vColor, 1.0);
        }
    )";

    program_.addShaderFromSourceCode(QOpenGLShader::Vertex, vertexShader);
    program_.addShaderFromSourceCode(QOpenGLShader::Fragment, fragmentShader);
    program_.link();

    vao_.create();
    pointBuffer_.create();

    vao_.bind();
    pointBuffer_.bind();
    pointBuffer_.setUsagePattern(QOpenGLBuffer::DynamicDraw);
    pointBuffer_.allocate(nullptr, 0);

    program_.bind();
    program_.enableAttributeArray(0);
    program_.setAttributeBuffer(0, GL_FLOAT, offsetof(GpuPoint, x), 3, sizeof(GpuPoint));
    program_.enableAttributeArray(1);
    program_.setAttributeBuffer(1, GL_FLOAT, offsetof(GpuPoint, r), 3, sizeof(GpuPoint));
    program_.release();

    pointBuffer_.release();
    vao_.release();

    if(!gpuPoints_.empty()) {
        pendingUpload_ = true;
    }
}

void PointCloudView::resizeGL(int width, int height) {
    glViewport(0, 0, width, height);
}

void PointCloudView::paintGL() {
    glClearColor(0.035f, 0.045f, 0.060f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if(pendingUpload_) {
        uploadGpuPoints();
    }

    if(glReady_ && uploadedPointCount_ > 0 && program_.isLinked()) {
        program_.bind();
        program_.setUniformValue("uMvp", viewProjectionMatrix());
        program_.setUniformValue("uPointSize", 2.0f);

        vao_.bind();
        glDrawArrays(GL_POINTS, 0, uploadedPointCount_);
        vao_.release();

        program_.release();
    }

    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setPen(QColor(214, 224, 232));
    painter.drawText(18, 26, QString("GPU points: %1").arg(cloud_.points.size()));
    painter.setPen(QColor(148, 166, 178));
    painter.drawText(18, 48, "Left drag: rotate    Right/Middle drag: pan    Wheel: zoom    4/5/6: X/Y/Z view");
}

void PointCloudView::mousePressEvent(QMouseEvent* event) {
    lastMouse_ = event->pos();
}

void PointCloudView::mouseMoveEvent(QMouseEvent* event) {
    const QPoint delta = event->pos() - lastMouse_;
    lastMouse_ = event->pos();

    if(event->buttons() & Qt::LeftButton) {
        viewUp_ = QVector3D(0.0f, 0.0f, 1.0f);
        yawDeg_ -= static_cast<float>(delta.x()) * 0.35f;
        pitchDeg_ = std::clamp(pitchDeg_ - static_cast<float>(delta.y()) * 0.28f, -89.0f, 89.0f);
    } else if((event->buttons() & Qt::RightButton) || (event->buttons() & Qt::MiddleButton)) {
        const float panScale = std::max(radius_, 0.05f) / std::max(zoom_, 0.01f) * 0.0026f;
        pan_ += (-cameraRight() * static_cast<float>(delta.x()) + cameraUp() * static_cast<float>(delta.y())) * panScale;
    }
    update();
}

void PointCloudView::wheelEvent(QWheelEvent* event) {
    const float steps = static_cast<float>(event->angleDelta().y()) / 120.0f;
    zoom_ = std::clamp(zoom_ * std::pow(1.12f, steps), 0.12f, 24.0f);
    update();
}

void PointCloudView::keyPressEvent(QKeyEvent* event) {
    switch(event->key()) {
    case Qt::Key_R:
        resetView();
        return;
    case Qt::Key_4:
        setAxisView(0, true);
        return;
    case Qt::Key_5:
        setAxisView(1, true);
        return;
    case Qt::Key_6:
        setAxisView(2, true);
        return;
    case Qt::Key_1:
        setAxisView(0, false);
        return;
    case Qt::Key_2:
        setAxisView(1, false);
        return;
    case Qt::Key_3:
        setAxisView(2, false);
        return;
    default:
        QOpenGLWidget::keyPressEvent(event);
        return;
    }
}

void PointCloudView::updateBounds() {
    if(cloud_.points.empty()) {
        center_ = QVector3D(0.0f, 0.0f, 0.0f);
        radius_ = 1.0f;
        return;
    }

    QVector3D minPt(cloud_.points[0].x, cloud_.points[0].y, cloud_.points[0].z);
    QVector3D maxPt = minPt;
    for(const PointXYZRGB& p : cloud_.points) {
        minPt.setX(std::min(minPt.x(), p.x));
        minPt.setY(std::min(minPt.y(), p.y));
        minPt.setZ(std::min(minPt.z(), p.z));
        maxPt.setX(std::max(maxPt.x(), p.x));
        maxPt.setY(std::max(maxPt.y(), p.y));
        maxPt.setZ(std::max(maxPt.z(), p.z));
    }

    center_ = (minPt + maxPt) * 0.5f;
    radius_ = std::max({(maxPt.x() - minPt.x()) * 0.5f, (maxPt.y() - minPt.y()) * 0.5f, (maxPt.z() - minPt.z()) * 0.5f, 0.05f});
}

void PointCloudView::rebuildGpuPoints() {
    gpuPoints_.clear();
    gpuPoints_.reserve(cloud_.points.size());
    for(const PointXYZRGB& p : cloud_.points) {
        GpuPoint gp;
        gp.x = p.x;
        gp.y = p.y;
        gp.z = p.z;
        gp.r = colorChannel(p.color.red());
        gp.g = colorChannel(p.color.green());
        gp.b = colorChannel(p.color.blue());
        gpuPoints_.push_back(gp);
    }
}

void PointCloudView::uploadGpuPoints() {
    if(!glReady_) {
        return;
    }

    pendingUpload_ = false;
    uploadedPointCount_ = static_cast<int>(std::min<std::size_t>(gpuPoints_.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));

    vao_.bind();
    pointBuffer_.bind();
    pointBuffer_.allocate(gpuPoints_.data(), uploadedPointCount_ * static_cast<int>(sizeof(GpuPoint)));
    pointBuffer_.release();
    vao_.release();
}

QMatrix4x4 PointCloudView::viewProjectionMatrix() const {
    QMatrix4x4 projection;
    const float aspect = height() > 0 ? static_cast<float>(width()) / static_cast<float>(height()) : 1.0f;
    projection.perspective(45.0f, aspect, 0.01f, 100.0f);

    const float distance = std::max(0.2f, radius_ * 4.0f / std::max(zoom_, 0.01f));
    const QVector3D target = center_ + pan_;
    const QVector3D eye = cameraEye(distance) + pan_;

    QMatrix4x4 view;
    view.lookAt(eye, target, viewUp_);
    return projection * view;
}

QVector3D PointCloudView::cameraEye(float distance) const {
    const float yaw = degToRad(yawDeg_);
    const float pitch = degToRad(pitchDeg_);
    return QVector3D(
        center_.x() + distance * std::cos(pitch) * std::cos(yaw),
        center_.y() + distance * std::cos(pitch) * std::sin(yaw),
        center_.z() + distance * std::sin(pitch));
}

QVector3D PointCloudView::cameraRight() const {
    const float distance = std::max(0.2f, radius_ * 4.0f / std::max(zoom_, 0.01f));
    const QVector3D target = center_ + pan_;
    const QVector3D forward = (target - (cameraEye(distance) + pan_)).normalized();
    return QVector3D::crossProduct(forward, viewUp_).normalized();
}

QVector3D PointCloudView::cameraUp() const {
    const float distance = std::max(0.2f, radius_ * 4.0f / std::max(zoom_, 0.01f));
    const QVector3D target = center_ + pan_;
    const QVector3D forward = (target - (cameraEye(distance) + pan_)).normalized();
    const QVector3D right = QVector3D::crossProduct(forward, viewUp_).normalized();
    return QVector3D::crossProduct(right, forward).normalized();
}

void PointCloudView::setAxisView(int axis, bool positive) {
    if(axis == 0) {
        yawDeg_ = positive ? 0.0f : 180.0f;
        pitchDeg_ = 0.0f;
        viewUp_ = QVector3D(0.0f, 0.0f, 1.0f);
    } else if(axis == 1) {
        yawDeg_ = positive ? 90.0f : -90.0f;
        pitchDeg_ = 0.0f;
        viewUp_ = QVector3D(0.0f, 0.0f, 1.0f);
    } else {
        yawDeg_ = 0.0f;
        pitchDeg_ = positive ? 89.0f : -89.0f;
        viewUp_ = QVector3D(0.0f, 1.0f, 0.0f);
    }
    update();
}
