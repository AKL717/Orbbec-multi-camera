#pragma once

#include <QColor>
#include <QMetaType>
#include <QString>

#include <vector>

struct PointXYZRGB {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    QColor color = QColor(210, 230, 255);
};

struct PointCloud {
    std::vector<PointXYZRGB> points;
    QString sourcePath;
};

struct FilterConfig {
    bool enabled = false;
    float xMin = -1.0f;
    float xMax = 1.0f;
    float yMin = -1.0f;
    float yMax = 1.0f;
    float zMin = -0.05f;
    float zMax = 0.8f;
    float sparseVoxel = 0.01f;
    float edgeFlapRadius = 0.04f;
    int sorMeanK = 16;
    float sorStddev = 1.0f;
};

Q_DECLARE_METATYPE(PointCloud)
