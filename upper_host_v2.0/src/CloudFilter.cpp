#include "CloudFilter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace {

struct VoxelAccum {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    int r = 0;
    int g = 0;
    int b = 0;
    int count = 0;
};

std::int64_t voxelKey(int ix, int iy, int iz) {
    constexpr std::int64_t bias = 1 << 20;
    return ((static_cast<std::int64_t>(ix) + bias) << 42) ^
           ((static_cast<std::int64_t>(iy) + bias) << 21) ^
           (static_cast<std::int64_t>(iz) + bias);
}

} // namespace

PointCloud applyPreviewFilter(const PointCloud& input, const FilterConfig& config) {
    if(!config.enabled) {
        return input;
    }

    PointCloud output;
    output.sourcePath = input.sourcePath;

    const float xMin = std::min(config.xMin, config.xMax);
    const float xMax = std::max(config.xMin, config.xMax);
    const float yMin = std::min(config.yMin, config.yMax);
    const float yMax = std::max(config.yMin, config.yMax);
    const float zMin = config.zMin;
    const float zMax = config.zMax;

    std::vector<PointXYZRGB> cropped;
    cropped.reserve(input.points.size());
    for(const PointXYZRGB& p : input.points) {
        if(p.x >= xMin && p.x <= xMax &&
           p.y >= yMin && p.y <= yMax &&
           p.z >= zMin && p.z <= zMax) {
            cropped.push_back(p);
        }
    }

    if(config.sparseVoxel <= 0.0001f || cropped.empty()) {
        output.points = std::move(cropped);
        return output;
    }

    const float inv = 1.0f / config.sparseVoxel;
    std::unordered_map<std::int64_t, VoxelAccum> voxels;
    voxels.reserve(cropped.size() / 2 + 1);
    for(const PointXYZRGB& p : cropped) {
        const int ix = static_cast<int>(std::floor(p.x * inv));
        const int iy = static_cast<int>(std::floor(p.y * inv));
        const int iz = static_cast<int>(std::floor(p.z * inv));
        VoxelAccum& acc = voxels[voxelKey(ix, iy, iz)];
        acc.x += p.x;
        acc.y += p.y;
        acc.z += p.z;
        acc.r += p.color.red();
        acc.g += p.color.green();
        acc.b += p.color.blue();
        ++acc.count;
    }

    output.points.reserve(voxels.size());
    for(const auto& item : voxels) {
        const VoxelAccum& acc = item.second;
        if(acc.count <= 0) {
            continue;
        }
        PointXYZRGB p;
        p.x = static_cast<float>(acc.x / acc.count);
        p.y = static_cast<float>(acc.y / acc.count);
        p.z = static_cast<float>(acc.z / acc.count);
        p.color = QColor(acc.r / acc.count, acc.g / acc.count, acc.b / acc.count);
        output.points.push_back(p);
    }
    return output;
}
