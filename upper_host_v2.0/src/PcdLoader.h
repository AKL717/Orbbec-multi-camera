#pragma once

#include "PointCloudTypes.h"

#include <QString>

class PcdLoader {
public:
    static PointCloud load(const QString& filePath);
};
