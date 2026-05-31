#include <opencv2/core.hpp>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/surface/mls.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct PointXYZ {
    float x;
    float y;
    float z;
};

struct VoxelKey {
    int x;
    int y;
    int z;

    bool operator==(const VoxelKey &other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey &key) const {
        size_t hx = std::hash<int>()(key.x);
        size_t hy = std::hash<int>()(key.y);
        size_t hz = std::hash<int>()(key.z);
        return hx ^ (hy << 1) ^ (hz << 2);
    }
};

struct PlaneModel {
    float a;
    float b;
    float c;
    float d;
    bool  valid = false;
};

struct ClusterSelection {
    cv::Vec3f minBound;
    cv::Vec3f maxBound;
    cv::Vec3f centroid;
    std::vector<VoxelKey> clusterVoxels;
    bool      valid = false;
};

struct LocalSurfaceFrame {
    cv::Vec3f centroid = cv::Vec3f(0.0f, 0.0f, 0.0f);
    cv::Vec3f normal = cv::Vec3f(0.0f, 0.0f, 1.0f);
    float     curvature = 0.0f;
    float     lambdaSmall = 0.0f;
    float     lambdaMid = 0.0f;
    float     lambdaLarge = 0.0f;
    bool      valid = false;
};

const float WORLD_CLOUD_VOXEL_SIZE_METERS       = 0.03f;
const float CLUSTER_VOXEL_SIZE_METERS           = 0.05f;
const float DENSITY_FILTER_VOXEL_SIZE_METERS    = 0.03f;
const float REFINE_CLUSTER_VOXEL_SIZE_METERS    = 0.02f;
const int   COARSE_FILTER_MIN_NEIGHBOR_POINTS   = 6;
const int   FINE_FILTER_MIN_NEIGHBOR_POINTS     = 10;
const float RANSAC_PLANE_DISTANCE_METERS        = 0.035f;
const int   RANSAC_ITERATIONS                   = 180;
const int   MAX_PLANES_TO_REMOVE                = 2;
const float MIN_PLANE_INLIER_RATIO              = 0.12f;
const float CLUSTER_BBOX_PADDING_METERS         = 0.10f;
const float GROUND_PLANE_MIN_NORMAL_Z           = 0.80f;
const float GROUND_PLANE_HEIGHT_MARGIN_METERS   = 0.22f;
const int   Z_THRESHOLD_HISTOGRAM_BINS          = 96;
const float FOREGROUND_Z_MIN_METERS             = 0.03f;
const float FOREGROUND_Z_MAX_METERS             = 0.40f;
const float PCA_TRIM_MAJOR_PERCENT              = 0.003f;
const float PCA_TRIM_MINOR_PERCENT              = 0.008f;
const float PCA_TRIM_MAJOR_MARGIN_METERS        = 0.08f;
const float PCA_TRIM_MINOR_MARGIN_METERS        = 0.05f;
const float EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE = 0.018f;
const int   EDGE_PRESERVING_NEIGHBOR_RADIUS     = 2;
const float BILATERAL_SPATIAL_SIGMA_METERS      = 0.03f;
const float BILATERAL_RANGE_SIGMA_METERS        = 0.012f;
const float NORMAL_MEDIAN_MAX_STEP_METERS       = 0.012f;
const float CURVATURE_EDGE_THRESHOLD            = 0.11f;
const float CURVATURE_SOFT_THRESHOLD            = 0.045f;
const float TANGENT_CULL_BASE_THRESHOLD_METERS  = 0.0035f;
const float TANGENT_CULL_MAD_SCALE              = 2.8f;
const float TANGENT_PROJECT_MAX_STEP_METERS     = 0.0065f;
const float BURR_SCORE_CURVATURE_PROTECT        = 0.085f;
const float BURR_SCORE_EDGENESS_PROTECT         = 0.32f;
const float BURR_SCORE_BASE_RESIDUAL_METERS     = 0.0012f;
const float BURR_SCORE_MAD_SCALE                = 1.10f;
const float BURR_SCORE_DISTANCE_MULTIPLIER      = 1.55f;
const float BURR_SCORE_THRESHOLD                = 2.15f;
const float BURR_SCORE_STRONG_THRESHOLD         = 1.75f;
const float EXACT_ROR_VOXEL_SIZE_METERS         = 0.012f;
const float EXACT_ROR_RADIUS_METERS             = 0.005f;
const int   EXACT_ROR_MIN_NEIGHBORS             = 10;
const float EXACT_ROR_STRONG_RADIUS_METERS      = 0.017f;
const int   EXACT_ROR_STRONG_MIN_NEIGHBORS      = 11;
const float DROR_BASE_RADIUS_METERS             = 0.012f;
const float DROR_RADIUS_SCALE                   = 2.4f;
const int   DROR_MIN_NEIGHBORS                  = 9;
const cv::Vec3f WORLD_CROP_MIN_METERS(-2.4f, -2.4f, -0.1f);
const cv::Vec3f WORLD_CROP_MAX_METERS(2.4f, 2.4f, 3.6f);

bool pointInsideWorldCrop(const PointXYZ &point) {
    return point.x >= WORLD_CROP_MIN_METERS[0] && point.x <= WORLD_CROP_MAX_METERS[0] && point.y >= WORLD_CROP_MIN_METERS[1]
           && point.y <= WORLD_CROP_MAX_METERS[1] && point.z >= WORLD_CROP_MIN_METERS[2] && point.z <= WORLD_CROP_MAX_METERS[2];
}

VoxelKey makeVoxelKey(const PointXYZ &point, float voxelSize) {
    return VoxelKey{ static_cast<int>(std::floor(point.x / voxelSize)), static_cast<int>(std::floor(point.y / voxelSize)),
                     static_cast<int>(std::floor(point.z / voxelSize)) };
}

std::string trim(const std::string &value) {
    size_t start = 0;
    while(start < value.size() && std::isspace(static_cast<unsigned char>(value[start])) != 0) {
        ++start;
    }

    size_t end = value.size();
    while(end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(start, end - start);
}

std::string deriveDefaultOutputPath(const std::string &inputPath) {
    size_t dotPos = inputPath.find_last_of('.');
    if(dotPos == std::string::npos) {
        return inputPath + "_pig_filtered.pcd";
    }
    return inputPath.substr(0, dotPos) + "_pig_filtered.pcd";
}

std::string deriveVariantOutputPath(const std::string &baseOutputPath, const std::string &suffix) {
    size_t dotPos = baseOutputPath.find_last_of('.');
    if(dotPos == std::string::npos) {
        return baseOutputPath + "_" + suffix;
    }
    return baseOutputPath.substr(0, dotPos) + "_" + suffix + baseOutputPath.substr(dotPos);
}

float computePercentile(std::vector<float> values, float q);

bool loadPCD(const std::string &path, std::vector<PointXYZ> &points, std::string &error) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if(!in.is_open()) {
        error = "Failed to open input file";
        return false;
    }

    std::string line;
    size_t      pointCount = 0;
    bool        isBinary = false;
    while(std::getline(in, line)) {
        std::string text = trim(line);
        if(text.rfind("POINTS", 0) == 0) {
            std::istringstream iss(text.substr(6));
            iss >> pointCount;
        }
        else if(text.rfind("DATA", 0) == 0) {
            std::string mode = trim(text.substr(4));
            isBinary = (mode == "binary");
            break;
        }
    }

    if(!isBinary) {
        error = "Only DATA binary PCD files are supported";
        return false;
    }
    if(pointCount == 0) {
        error = "PCD file has no valid POINTS entry";
        return false;
    }

    points.resize(pointCount);
    in.read(reinterpret_cast<char *>(&points[0]), static_cast<std::streamsize>(pointCount * sizeof(PointXYZ)));
    if(!in) {
        error = "Failed to read binary point data";
        return false;
    }
    return true;
}

bool savePCD(const std::string &path, const std::vector<PointXYZ> &points, std::string &error) {
    std::ofstream out(path.c_str(), std::ios::binary);
    if(!out.is_open()) {
        error = "Failed to create output file";
        return false;
    }

    std::string header = "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH " + std::to_string(points.size())
                         + "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " + std::to_string(points.size()) + "\nDATA binary\n";
    out.write(header.c_str(), static_cast<std::streamsize>(header.size()));
    if(!points.empty()) {
        out.write(reinterpret_cast<const char *>(&points[0]), static_cast<std::streamsize>(points.size() * sizeof(PointXYZ)));
    }
    if(!out) {
        error = "Failed to write output PCD file";
        return false;
    }
    return true;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr toPclCloud(const std::vector<PointXYZ> &points) {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    cloud->reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        cloud->push_back(pcl::PointXYZ(points[i].x, points[i].y, points[i].z));
    }
    cloud->width = static_cast<uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = false;
    return cloud;
}

std::vector<PointXYZ> fromPclCloud(const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud) {
    std::vector<PointXYZ> points;
    if(!cloud) {
        return points;
    }
    points.reserve(cloud->size());
    for(size_t i = 0; i < cloud->size(); ++i) {
        const pcl::PointXYZ &p = (*cloud)[i];
        points.push_back(PointXYZ{ p.x, p.y, p.z });
    }
    return points;
}

std::vector<PointXYZ> pclStatisticalOutlierRemoval(const std::vector<PointXYZ> &points, int meanK, double stddevMulThresh) {
    if(points.size() < static_cast<size_t>(meanK + 1)) {
        return points;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr input = toPclCloud(points);
    pcl::PointCloud<pcl::PointXYZ>::Ptr output(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
    sor.setInputCloud(input);
    sor.setMeanK(meanK);
    sor.setStddevMulThresh(stddevMulThresh);
    sor.filter(*output);
    return fromPclCloud(output);
}

std::vector<PointXYZ> pclRadiusOutlierRemoval(const std::vector<PointXYZ> &points, double radius, int minNeighbors) {
    if(points.size() < static_cast<size_t>(minNeighbors + 1)) {
        return points;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr input = toPclCloud(points);
    pcl::PointCloud<pcl::PointXYZ>::Ptr output(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::RadiusOutlierRemoval<pcl::PointXYZ> ror;
    ror.setInputCloud(input);
    ror.setRadiusSearch(radius);
    ror.setMinNeighborsInRadius(minNeighbors);
    ror.filter(*output);
    return fromPclCloud(output);
}

std::vector<PointXYZ> pclMovingLeastSquares(const std::vector<PointXYZ> &points, double searchRadius, int polynomialOrder) {
    if(points.size() < 80) {
        return points;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr input = toPclCloud(points);
    pcl::PointCloud<pcl::PointXYZ>::Ptr output(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    pcl::MovingLeastSquares<pcl::PointXYZ, pcl::PointXYZ> mls;
    mls.setInputCloud(input);
    mls.setSearchMethod(tree);
    mls.setSearchRadius(searchRadius);
    mls.setPolynomialOrder(polynomialOrder);
    mls.setComputeNormals(false);
    mls.setUpsamplingMethod(pcl::MovingLeastSquares<pcl::PointXYZ, pcl::PointXYZ>::NONE);
    mls.process(*output);
    return fromPclCloud(output);
}

std::vector<PointXYZ> pclSorRorMlsPipeline(const std::vector<PointXYZ> &points,
                                           int                          sorMeanK,
                                           double                       sorStddev,
                                           double                       rorRadius,
                                           int                          rorMinNeighbors,
                                           double                       mlsRadius,
                                           int                          polynomialOrder) {
    std::vector<PointXYZ> filtered = pclStatisticalOutlierRemoval(points, sorMeanK, sorStddev);
    filtered = pclRadiusOutlierRemoval(filtered, rorRadius, rorMinNeighbors);
    filtered = pclMovingLeastSquares(filtered, mlsRadius, polynomialOrder);
    return filtered;
}

std::vector<PointXYZ> cropToWorld(const std::vector<PointXYZ> &points) {
    std::vector<PointXYZ> cropped;
    cropped.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        if(pointInsideWorldCrop(points[i])) {
            cropped.push_back(points[i]);
        }
    }
    return cropped;
}

std::vector<PointXYZ> voxelDownsample(const std::vector<PointXYZ> &points, float voxelSize) {
    struct VoxelAccum {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        int    count = 0;
    };

    std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> accum;
    accum.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        VoxelKey key = makeVoxelKey(points[i], voxelSize);
        VoxelAccum &cell = accum[key];
        cell.x += points[i].x;
        cell.y += points[i].y;
        cell.z += points[i].z;
        cell.count += 1;
    }

    std::vector<PointXYZ> downsampled;
    downsampled.reserve(accum.size());
    for(std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash>::const_iterator it = accum.begin(); it != accum.end(); ++it) {
        if(it->second.count <= 0) {
            continue;
        }
        PointXYZ point;
        point.x = static_cast<float>(it->second.x / it->second.count);
        point.y = static_cast<float>(it->second.y / it->second.count);
        point.z = static_cast<float>(it->second.z / it->second.count);
        downsampled.push_back(point);
    }
    return downsampled;
}

std::vector<PointXYZ> densityFilterByVoxelNeighborhood(const std::vector<PointXYZ> &points, float voxelSize, int minNeighborPoints) {
    if(points.empty()) {
        return points;
    }

    std::unordered_map<VoxelKey, int, VoxelKeyHash> voxelCounts;
    voxelCounts.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        voxelCounts[makeVoxelKey(points[i], voxelSize)] += 1;
    }

    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        VoxelKey key = makeVoxelKey(points[i], voxelSize);
        int      localCount = 0;
        for(int dx = -1; dx <= 1; ++dx) {
            for(int dy = -1; dy <= 1; ++dy) {
                for(int dz = -1; dz <= 1; ++dz) {
                    VoxelKey neighbor = { key.x + dx, key.y + dy, key.z + dz };
                    std::unordered_map<VoxelKey, int, VoxelKeyHash>::const_iterator it = voxelCounts.find(neighbor);
                    if(it != voxelCounts.end()) {
                        localCount += it->second;
                    }
                }
            }
        }

        if(localCount >= minNeighborPoints) {
            filtered.push_back(points[i]);
        }
    }
    return filtered;
}

typedef std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash> VoxelMemberMap;

VoxelMemberMap buildVoxelMemberMap(const std::vector<PointXYZ> &points, float voxelSize) {
    VoxelMemberMap voxelMembers;
    voxelMembers.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        voxelMembers[makeVoxelKey(points[i], voxelSize)].push_back(static_cast<int>(i));
    }
    return voxelMembers;
}

std::vector<int> collectNeighborIndices(const PointXYZ &point, const VoxelMemberMap &voxelMembers, float voxelSize, int radiusInVoxels) {
    std::vector<int> indices;
    VoxelKey         key = makeVoxelKey(point, voxelSize);
    for(int dx = -radiusInVoxels; dx <= radiusInVoxels; ++dx) {
        for(int dy = -radiusInVoxels; dy <= radiusInVoxels; ++dy) {
            for(int dz = -radiusInVoxels; dz <= radiusInVoxels; ++dz) {
                VoxelKey neighbor = { key.x + dx, key.y + dy, key.z + dz };
                VoxelMemberMap::const_iterator it = voxelMembers.find(neighbor);
                if(it != voxelMembers.end()) {
                    indices.insert(indices.end(), it->second.begin(), it->second.end());
                }
            }
        }
    }
    return indices;
}

std::vector<PointXYZ> radiusDownsample(const std::vector<PointXYZ> &points, float radiusMeters) {
    if(points.size() < 2 || radiusMeters <= 0.0f) {
        return points;
    }

    VoxelMemberMap voxelMembers = buildVoxelMemberMap(points, radiusMeters);
    std::vector<char> suppressed(points.size(), 0);
    std::vector<PointXYZ> downsampled;
    downsampled.reserve(points.size());
    const float radius2 = radiusMeters * radiusMeters;

    for(size_t i = 0; i < points.size(); ++i) {
        if(suppressed[i] != 0) {
            continue;
        }

        downsampled.push_back(points[i]);
        VoxelKey key = makeVoxelKey(points[i], radiusMeters);
        for(int dx = -1; dx <= 1; ++dx) {
            for(int dy = -1; dy <= 1; ++dy) {
                for(int dz = -1; dz <= 1; ++dz) {
                    VoxelKey neighbor = { key.x + dx, key.y + dy, key.z + dz };
                    VoxelMemberMap::const_iterator it = voxelMembers.find(neighbor);
                    if(it == voxelMembers.end()) {
                        continue;
                    }
                    for(size_t idx = 0; idx < it->second.size(); ++idx) {
                        int candidate = it->second[idx];
                        if(suppressed[candidate] != 0) {
                            continue;
                        }
                        float ddx = points[candidate].x - points[i].x;
                        float ddy = points[candidate].y - points[i].y;
                        float ddz = points[candidate].z - points[i].z;
                        if(ddx * ddx + ddy * ddy + ddz * ddz <= radius2) {
                            suppressed[candidate] = 1;
                        }
                    }
                }
            }
        }
    }

    return downsampled;
}

std::vector<PointXYZ> randomDownsample(const std::vector<PointXYZ> &points, float keepRatio, uint32_t seed) {
    if(points.empty() || keepRatio >= 1.0f) {
        return points;
    }
    if(keepRatio <= 0.0f) {
        return std::vector<PointXYZ>();
    }

    size_t keepCount = static_cast<size_t>(std::round(points.size() * keepRatio));
    keepCount = std::max<size_t>(1, std::min(points.size(), keepCount));

    std::vector<size_t> indices(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        indices[i] = i;
    }

    std::mt19937 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);
    indices.resize(keepCount);
    std::sort(indices.begin(), indices.end());

    std::vector<PointXYZ> downsampled;
    downsampled.reserve(keepCount);
    for(size_t i = 0; i < indices.size(); ++i) {
        downsampled.push_back(points[indices[i]]);
    }
    return downsampled;
}

std::vector<PointXYZ> statisticalOutlierFilterApprox(const std::vector<PointXYZ> &points, float voxelSize, int neighborCount, float stdMultiplier) {
    if(points.size() < static_cast<size_t>(neighborCount + 1)) {
        return points;
    }

    VoxelMemberMap       voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<float>   meanDistances(points.size(), 0.0f);
    std::vector<float>   validMeans;
    validMeans.reserve(points.size());
    std::vector<float>   distances;

    for(size_t i = 0; i < points.size(); ++i) {
        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, 1);
        if(candidates.size() < static_cast<size_t>(neighborCount + 1)) {
            candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, 2);
        }
        distances.clear();
        distances.reserve(candidates.size());
        for(size_t j = 0; j < candidates.size(); ++j) {
            int idx = candidates[j];
            if(idx == static_cast<int>(i)) {
                continue;
            }
            float dx = points[idx].x - points[i].x;
            float dy = points[idx].y - points[i].y;
            float dz = points[idx].z - points[i].z;
            distances.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        if(distances.size() < static_cast<size_t>(neighborCount)) {
            meanDistances[i] = 0.0f;
            continue;
        }

        std::nth_element(distances.begin(), distances.begin() + neighborCount, distances.end());
        float sum = 0.0f;
        for(int k = 0; k < neighborCount; ++k) {
            sum += distances[k];
        }
        meanDistances[i] = sum / static_cast<float>(neighborCount);
        validMeans.push_back(meanDistances[i]);
    }

    if(validMeans.empty()) {
        return points;
    }

    double mean = 0.0;
    for(size_t i = 0; i < validMeans.size(); ++i) {
        mean += validMeans[i];
    }
    mean /= static_cast<double>(validMeans.size());

    double variance = 0.0;
    for(size_t i = 0; i < validMeans.size(); ++i) {
        double diff = validMeans[i] - mean;
        variance += diff * diff;
    }
    variance /= static_cast<double>(validMeans.size());
    float threshold = static_cast<float>(mean + stdMultiplier * std::sqrt(variance));

    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        if(!std::isfinite(meanDistances[i]) || meanDistances[i] == 0.0f || meanDistances[i] <= threshold) {
            filtered.push_back(points[i]);
        }
    }
    return filtered;
}

std::vector<PointXYZ> gaussianSmoothPointCloud(const std::vector<PointXYZ> &points, float voxelSize, float sigmaSpatial) {
    if(points.size() < 50) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> smoothed = points;
    const float           sigma2 = sigmaSpatial * sigmaSpatial * 2.0f;

    for(size_t i = 0; i < points.size(); ++i) {
        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, 1);
        if(candidates.size() < 4) {
            continue;
        }

        double sumWeight = 0.0;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        for(size_t j = 0; j < candidates.size(); ++j) {
            int idx = candidates[j];
            float dx = points[idx].x - points[i].x;
            float dy = points[idx].y - points[i].y;
            float dz = points[idx].z - points[i].z;
            float dist2 = dx * dx + dy * dy + dz * dz;
            float w = std::exp(-dist2 / std::max(1e-6f, sigma2));
            sumWeight += w;
            x += points[idx].x * w;
            y += points[idx].y * w;
            z += points[idx].z * w;
        }
        if(sumWeight > 0.0) {
            smoothed[i].x = static_cast<float>(x / sumWeight);
            smoothed[i].y = static_cast<float>(y / sumWeight);
            smoothed[i].z = static_cast<float>(z / sumWeight);
        }
    }
    return smoothed;
}

LocalSurfaceFrame estimateLocalSurfaceFrame(const std::vector<PointXYZ> &points,
                                            const VoxelMemberMap        &voxelMembers,
                                            size_t                       pointIndex,
                                            float                        voxelSize,
                                            int                          radiusInVoxels) {
    LocalSurfaceFrame frame;
    if(pointIndex >= points.size()) {
        return frame;
    }

    std::vector<int> candidates = collectNeighborIndices(points[pointIndex], voxelMembers, voxelSize, radiusInVoxels);
    if(candidates.size() < 8) {
        return frame;
    }

    cv::Mat samples(static_cast<int>(candidates.size()), 3, CV_32F);
    cv::Vec3f centroid(0.0f, 0.0f, 0.0f);
    for(size_t i = 0; i < candidates.size(); ++i) {
        const PointXYZ &p = points[candidates[i]];
        samples.at<float>(static_cast<int>(i), 0) = p.x;
        samples.at<float>(static_cast<int>(i), 1) = p.y;
        samples.at<float>(static_cast<int>(i), 2) = p.z;
        centroid += cv::Vec3f(p.x, p.y, p.z);
    }
    centroid *= (1.0f / static_cast<float>(candidates.size()));

    cv::PCA pca(samples, cv::Mat(), cv::PCA::DATA_AS_ROW);
    if(pca.eigenvectors.rows < 3 || pca.eigenvalues.rows < 3) {
        return frame;
    }

    cv::Vec3f normal(pca.eigenvectors.at<float>(2, 0), pca.eigenvectors.at<float>(2, 1), pca.eigenvectors.at<float>(2, 2));
    float     normalNorm = cv::norm(normal);
    if(normalNorm < 1e-6f) {
        return frame;
    }
    normal *= (1.0f / normalNorm);

    cv::Vec3f pointVec(points[pointIndex].x, points[pointIndex].y, points[pointIndex].z);
    if((pointVec - centroid).dot(normal) < 0.0f) {
        normal *= -1.0f;
    }

    float lambda0 = pca.eigenvalues.at<float>(2, 0);
    float lambda1 = pca.eigenvalues.at<float>(1, 0);
    float lambda2 = pca.eigenvalues.at<float>(0, 0);
    float lambdaSum = std::max(1e-6f, lambda0 + lambda1 + lambda2);

    frame.centroid = centroid;
    frame.normal = normal;
    frame.curvature = std::max(0.0f, std::min(1.0f, lambda0 / lambdaSum));
    frame.lambdaSmall = lambda0;
    frame.lambdaMid = lambda1;
    frame.lambdaLarge = lambda2;
    frame.valid = true;
    return frame;
}

float computeAdaptiveNormalMoveScale(float curvature) {
    if(curvature >= CURVATURE_EDGE_THRESHOLD) {
        return 0.15f;
    }
    if(curvature <= CURVATURE_SOFT_THRESHOLD) {
        return 1.0f;
    }

    float t = (curvature - CURVATURE_SOFT_THRESHOLD) / std::max(1e-6f, CURVATURE_EDGE_THRESHOLD - CURVATURE_SOFT_THRESHOLD);
    return 1.0f - 0.85f * t;
}

std::vector<PointXYZ> bilateralNormalSmoothPointCloud(const std::vector<PointXYZ> &points, float voxelSize, int radiusInVoxels) {
    if(points.size() < 80) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> smoothed = points;
    const float           sigmaSpatial2 = 2.0f * BILATERAL_SPATIAL_SIGMA_METERS * BILATERAL_SPATIAL_SIGMA_METERS;
    const float           sigmaRange2 = 2.0f * BILATERAL_RANGE_SIGMA_METERS * BILATERAL_RANGE_SIGMA_METERS;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, radiusInVoxels);
        if(!frame.valid) {
            continue;
        }

        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, radiusInVoxels);
        if(candidates.size() < 8) {
            continue;
        }

        cv::Vec3f pointVec(points[i].x, points[i].y, points[i].z);
        float     centerOffset = (pointVec - frame.centroid).dot(frame.normal);
        double    sumWeight = 0.0;
        double    weightedOffset = 0.0;

        for(size_t j = 0; j < candidates.size(); ++j) {
            const PointXYZ &neighbor = points[candidates[j]];
            cv::Vec3f       neighborVec(neighbor.x, neighbor.y, neighbor.z);
            cv::Vec3f       delta = neighborVec - pointVec;
            float           dist2 = delta.dot(delta);
            float           neighborOffset = (neighborVec - frame.centroid).dot(frame.normal);
            float           range = neighborOffset - centerOffset;
            float           spatialWeight = std::exp(-dist2 / std::max(1e-6f, sigmaSpatial2));
            float           rangeWeight = std::exp(-(range * range) / std::max(1e-6f, sigmaRange2));
            double          w = static_cast<double>(spatialWeight * rangeWeight);
            sumWeight += w;
            weightedOffset += static_cast<double>(neighborOffset) * w;
        }

        if(sumWeight <= 0.0) {
            continue;
        }

        float targetOffset = static_cast<float>(weightedOffset / sumWeight);
        float moveScale = computeAdaptiveNormalMoveScale(frame.curvature);
        float deltaOffset = (targetOffset - centerOffset) * moveScale;
        smoothed[i].x = points[i].x + frame.normal[0] * deltaOffset;
        smoothed[i].y = points[i].y + frame.normal[1] * deltaOffset;
        smoothed[i].z = points[i].z + frame.normal[2] * deltaOffset;
    }

    return smoothed;
}

std::vector<PointXYZ> normalMedianDenoisePointCloud(const std::vector<PointXYZ> &points, float voxelSize, int radiusInVoxels) {
    if(points.size() < 80) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> filtered = points;
    std::vector<float>    offsets;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, radiusInVoxels);
        if(!frame.valid) {
            continue;
        }

        if(frame.curvature > CURVATURE_EDGE_THRESHOLD) {
            continue;
        }

        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, radiusInVoxels);
        if(candidates.size() < 8) {
            continue;
        }

        offsets.clear();
        offsets.reserve(candidates.size());
        for(size_t j = 0; j < candidates.size(); ++j) {
            const PointXYZ &neighbor = points[candidates[j]];
            cv::Vec3f       neighborVec(neighbor.x, neighbor.y, neighbor.z);
            offsets.push_back((neighborVec - frame.centroid).dot(frame.normal));
        }
        if(offsets.size() < 5) {
            continue;
        }

        size_t mid = offsets.size() / 2;
        std::nth_element(offsets.begin(), offsets.begin() + mid, offsets.end());
        float medianOffset = offsets[mid];
        cv::Vec3f pointVec(points[i].x, points[i].y, points[i].z);
        float currentOffset = (pointVec - frame.centroid).dot(frame.normal);
        float deltaOffset = medianOffset - currentOffset;
        deltaOffset = std::max(-NORMAL_MEDIAN_MAX_STEP_METERS, std::min(NORMAL_MEDIAN_MAX_STEP_METERS, deltaOffset));
        filtered[i].x = points[i].x + frame.normal[0] * deltaOffset;
        filtered[i].y = points[i].y + frame.normal[1] * deltaOffset;
        filtered[i].z = points[i].z + frame.normal[2] * deltaOffset;
    }

    return filtered;
}

std::vector<PointXYZ> movingLeastSquaresLite(const std::vector<PointXYZ> &points, float voxelSize, int radiusInVoxels) {
    if(points.size() < 80) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> smoothed = points;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, radiusInVoxels);
        if(!frame.valid) {
            continue;
        }

        float moveScale = computeAdaptiveNormalMoveScale(frame.curvature);
        moveScale = std::min(0.75f, moveScale);

        cv::Vec3f pointVec(points[i].x, points[i].y, points[i].z);
        float     offset = (pointVec - frame.centroid).dot(frame.normal);
        float     deltaOffset = -offset * 0.45f * moveScale;
        if(std::fabs(deltaOffset) > NORMAL_MEDIAN_MAX_STEP_METERS) {
            deltaOffset = (deltaOffset > 0.0f ? 1.0f : -1.0f) * NORMAL_MEDIAN_MAX_STEP_METERS;
        }

        smoothed[i].x = points[i].x + frame.normal[0] * deltaOffset;
        smoothed[i].y = points[i].y + frame.normal[1] * deltaOffset;
        smoothed[i].z = points[i].z + frame.normal[2] * deltaOffset;
    }

    return smoothed;
}

std::vector<PointXYZ> tangentPlaneResidualCullCustom(const std::vector<PointXYZ> &points,
                                                     float                        voxelSize,
                                                     int                          radiusInVoxels,
                                                     float                        baseThreshold,
                                                     float                        madScale) {
    if(points.size() < 100) {
        return points;
    }

    VoxelMemberMap      voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    std::vector<float> residuals;
    std::vector<float> absDeviation;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, radiusInVoxels);
        if(!frame.valid) {
            filtered.push_back(points[i]);
            continue;
        }

        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, radiusInVoxels);
        if(candidates.size() < 10) {
            filtered.push_back(points[i]);
            continue;
        }

        residuals.clear();
        residuals.reserve(candidates.size());
        for(size_t j = 0; j < candidates.size(); ++j) {
            const PointXYZ &neighbor = points[candidates[j]];
            cv::Vec3f       neighborVec(neighbor.x, neighbor.y, neighbor.z);
            residuals.push_back((neighborVec - frame.centroid).dot(frame.normal));
        }

        size_t medianIndex = residuals.size() / 2;
        std::nth_element(residuals.begin(), residuals.begin() + medianIndex, residuals.end());
        float medianResidual = residuals[medianIndex];

        absDeviation.clear();
        absDeviation.reserve(residuals.size());
        for(size_t j = 0; j < residuals.size(); ++j) {
            absDeviation.push_back(std::fabs(residuals[j] - medianResidual));
        }
        size_t madIndex = absDeviation.size() / 2;
        std::nth_element(absDeviation.begin(), absDeviation.begin() + madIndex, absDeviation.end());
        float mad = absDeviation[madIndex];

        cv::Vec3f pointVec(points[i].x, points[i].y, points[i].z);
        float currentResidual = std::fabs((pointVec - frame.centroid).dot(frame.normal) - medianResidual);
        float threshold = std::max(baseThreshold, mad * madScale);
        threshold *= 0.9f + 2.2f * (1.0f - computeAdaptiveNormalMoveScale(frame.curvature));

        if(currentResidual <= threshold) {
            filtered.push_back(points[i]);
        }
    }

    if(filtered.size() < points.size() * 0.55f) {
        return points;
    }
    return filtered;
}

std::vector<PointXYZ> tangentPlaneResidualCull(const std::vector<PointXYZ> &points, float voxelSize, int radiusInVoxels) {
    return tangentPlaneResidualCullCustom(points, voxelSize, radiusInVoxels, TANGENT_CULL_BASE_THRESHOLD_METERS, TANGENT_CULL_MAD_SCALE);
}

std::vector<PointXYZ> iterativeTangentPlaneResidualCull(const std::vector<PointXYZ> &points,
                                                        float                        voxelSize,
                                                        int                          radiusInVoxels,
                                                        float                        baseThreshold,
                                                        float                        madScale,
                                                        int                          passes) {
    std::vector<PointXYZ> working = points;
    for(int pass = 0; pass < passes; ++pass) {
        std::vector<PointXYZ> filtered = tangentPlaneResidualCullCustom(working, voxelSize, radiusInVoxels, baseThreshold, madScale);
        if(filtered.size() >= working.size() * 0.995f) {
            break;
        }
        if(filtered.size() < working.size() * 0.45f) {
            break;
        }
        working.swap(filtered);
    }
    return working;
}

std::vector<PointXYZ> burrScoreCullPointCloud(const std::vector<PointXYZ> &points,
                                              float                        voxelSize,
                                              int                          radiusInVoxels,
                                              float                        scoreThreshold) {
    if(points.size() < 120) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    std::vector<float> residuals;
    std::vector<float> absDeviation;
    std::vector<float> neighborDistances;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, radiusInVoxels);
        if(!frame.valid) {
            filtered.push_back(points[i]);
            continue;
        }

        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, radiusInVoxels);
        if(candidates.size() < 12) {
            filtered.push_back(points[i]);
            continue;
        }

        float edgeness = frame.lambdaLarge > 1e-8f ? std::sqrt(std::max(0.0f, frame.lambdaMid / frame.lambdaLarge)) : 0.0f;
        if(frame.curvature >= BURR_SCORE_CURVATURE_PROTECT || edgeness <= BURR_SCORE_EDGENESS_PROTECT) {
            filtered.push_back(points[i]);
            continue;
        }

        residuals.clear();
        absDeviation.clear();
        neighborDistances.clear();
        residuals.reserve(candidates.size());
        neighborDistances.reserve(candidates.size());

        cv::Vec3f pointVec(points[i].x, points[i].y, points[i].z);
        for(size_t j = 0; j < candidates.size(); ++j) {
            int idx = candidates[j];
            const PointXYZ &neighbor = points[idx];
            cv::Vec3f neighborVec(neighbor.x, neighbor.y, neighbor.z);
            residuals.push_back((neighborVec - frame.centroid).dot(frame.normal));
            if(idx != static_cast<int>(i)) {
                cv::Vec3f delta = neighborVec - pointVec;
                neighborDistances.push_back(std::sqrt(delta.dot(delta)));
            }
        }

        if(residuals.size() < 8 || neighborDistances.size() < 6) {
            filtered.push_back(points[i]);
            continue;
        }

        size_t residualMid = residuals.size() / 2;
        std::nth_element(residuals.begin(), residuals.begin() + residualMid, residuals.end());
        float medianResidual = residuals[residualMid];

        absDeviation.reserve(residuals.size());
        for(size_t j = 0; j < residuals.size(); ++j) {
            absDeviation.push_back(std::fabs(residuals[j] - medianResidual));
        }
        size_t madMid = absDeviation.size() / 2;
        std::nth_element(absDeviation.begin(), absDeviation.begin() + madMid, absDeviation.end());
        float madResidual = absDeviation[madMid];

        size_t distMid = neighborDistances.size() / 2;
        std::nth_element(neighborDistances.begin(), neighborDistances.begin() + distMid, neighborDistances.end());
        float medianNeighborDistance = neighborDistances[distMid];
        size_t distUse = std::min<size_t>(6, neighborDistances.size());
        std::nth_element(neighborDistances.begin(), neighborDistances.begin() + distUse - 1, neighborDistances.end());
        float meanNearestDistance = 0.0f;
        for(size_t j = 0; j < distUse; ++j) {
            meanNearestDistance += neighborDistances[j];
        }
        meanNearestDistance /= static_cast<float>(distUse);

        float pointResidual = std::fabs((pointVec - frame.centroid).dot(frame.normal) - medianResidual);
        float residualScale = std::max(BURR_SCORE_BASE_RESIDUAL_METERS, madResidual * BURR_SCORE_MAD_SCALE);
        float distanceScale = std::max(0.0015f, medianNeighborDistance * BURR_SCORE_DISTANCE_MULTIPLIER);
        float residualScore = pointResidual / residualScale;
        float distanceScore = meanNearestDistance / distanceScale;
        float burrScore = residualScore + distanceScore;

        if(burrScore <= scoreThreshold) {
            filtered.push_back(points[i]);
        }
    }

    if(filtered.size() < points.size() * 0.50f) {
        return points;
    }
    return filtered;
}

std::vector<PointXYZ> exactRadiusOutlierRemoval(const std::vector<PointXYZ> &points,
                                                float                        voxelSize,
                                                float                        radiusMeters,
                                                int                          minNeighbors) {
    if(points.size() < 100) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    const float radius2 = radiusMeters * radiusMeters;
    const int   radiusInVoxels = std::max(1, static_cast<int>(std::ceil(radiusMeters / voxelSize)));

    for(size_t i = 0; i < points.size(); ++i) {
        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, radiusInVoxels);
        int              neighborCount = 0;
        for(size_t j = 0; j < candidates.size(); ++j) {
            int idx = candidates[j];
            if(idx == static_cast<int>(i)) {
                continue;
            }
            float dx = points[idx].x - points[i].x;
            float dy = points[idx].y - points[i].y;
            float dz = points[idx].z - points[i].z;
            float dist2 = dx * dx + dy * dy + dz * dz;
            if(dist2 <= radius2) {
                neighborCount += 1;
                if(neighborCount >= minNeighbors) {
                    break;
                }
            }
        }
        if(neighborCount >= minNeighbors) {
            filtered.push_back(points[i]);
        }
    }

    if(filtered.size() < points.size() * 0.45f) {
        return points;
    }
    return filtered;
}

std::vector<PointXYZ> dynamicRadiusOutlierRemoval(const std::vector<PointXYZ> &points,
                                                  float                        voxelSize,
                                                  float                        baseRadiusMeters,
                                                  float                        radiusScale,
                                                  int                          minNeighbors) {
    if(points.size() < 100) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    std::vector<float> distances;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, 2);
        std::vector<int>   candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, 3);
        if(candidates.size() < static_cast<size_t>(minNeighbors + 1)) {
            continue;
        }

        distances.clear();
        distances.reserve(candidates.size());
        for(size_t j = 0; j < candidates.size(); ++j) {
            int idx = candidates[j];
            if(idx == static_cast<int>(i)) {
                continue;
            }
            float dx = points[idx].x - points[i].x;
            float dy = points[idx].y - points[i].y;
            float dz = points[idx].z - points[i].z;
            distances.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        if(distances.size() < static_cast<size_t>(minNeighbors)) {
            continue;
        }

        size_t useCount = std::min<size_t>(8, distances.size());
        std::nth_element(distances.begin(), distances.begin() + useCount - 1, distances.end());
        float meanNearest = 0.0f;
        for(size_t j = 0; j < useCount; ++j) {
            meanNearest += distances[j];
        }
        meanNearest /= static_cast<float>(useCount);

        float adaptiveRadius = std::max(baseRadiusMeters, meanNearest * radiusScale);
        if(frame.valid && frame.curvature > BURR_SCORE_CURVATURE_PROTECT) {
            adaptiveRadius *= 0.92f;
        }
        float adaptiveRadius2 = adaptiveRadius * adaptiveRadius;

        int neighborCount = 0;
        for(size_t j = 0; j < distances.size(); ++j) {
            float dist = distances[j];
            if(dist * dist <= adaptiveRadius2) {
                neighborCount += 1;
                if(neighborCount >= minNeighbors) {
                    break;
                }
            }
        }

        if(neighborCount >= minNeighbors) {
            filtered.push_back(points[i]);
        }
    }

    if(filtered.size() < points.size() * 0.45f) {
        return points;
    }
    return filtered;
}

std::vector<PointXYZ> tangentPlaneResidualProject(const std::vector<PointXYZ> &points, float voxelSize, int radiusInVoxels) {
    if(points.size() < 100) {
        return points;
    }

    VoxelMemberMap        voxelMembers = buildVoxelMemberMap(points, voxelSize);
    std::vector<PointXYZ> projected = points;
    std::vector<float>    residuals;

    for(size_t i = 0; i < points.size(); ++i) {
        LocalSurfaceFrame frame = estimateLocalSurfaceFrame(points, voxelMembers, i, voxelSize, radiusInVoxels);
        if(!frame.valid) {
            continue;
        }

        if(frame.curvature > CURVATURE_EDGE_THRESHOLD) {
            continue;
        }

        std::vector<int> candidates = collectNeighborIndices(points[i], voxelMembers, voxelSize, radiusInVoxels);
        if(candidates.size() < 10) {
            continue;
        }

        residuals.clear();
        residuals.reserve(candidates.size());
        for(size_t j = 0; j < candidates.size(); ++j) {
            const PointXYZ &neighbor = points[candidates[j]];
            cv::Vec3f       neighborVec(neighbor.x, neighbor.y, neighbor.z);
            residuals.push_back((neighborVec - frame.centroid).dot(frame.normal));
        }

        size_t medianIndex = residuals.size() / 2;
        std::nth_element(residuals.begin(), residuals.begin() + medianIndex, residuals.end());
        float medianResidual = residuals[medianIndex];

        cv::Vec3f pointVec(points[i].x, points[i].y, points[i].z);
        float currentResidual = (pointVec - frame.centroid).dot(frame.normal);
        float delta = (medianResidual - currentResidual) * 0.65f;
        delta = std::max(-TANGENT_PROJECT_MAX_STEP_METERS, std::min(TANGENT_PROJECT_MAX_STEP_METERS, delta));
        projected[i].x = points[i].x + frame.normal[0] * delta;
        projected[i].y = points[i].y + frame.normal[1] * delta;
        projected[i].z = points[i].z + frame.normal[2] * delta;
    }

    return projected;
}

PlaneModel fitPlaneFromPoints(const PointXYZ &p0, const PointXYZ &p1, const PointXYZ &p2) {
    cv::Vec3f v1(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    cv::Vec3f v2(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
    cv::Vec3f normal = v1.cross(v2);
    float     norm = cv::norm(normal);
    PlaneModel plane;
    if(norm < 1e-6f) {
        return plane;
    }
    normal /= norm;
    plane.a = normal[0];
    plane.b = normal[1];
    plane.c = normal[2];
    plane.d = -(plane.a * p0.x + plane.b * p0.y + plane.c * p0.z);
    plane.valid = true;
    return plane;
}

float pointToPlaneDistance(const PointXYZ &point, const PlaneModel &plane) {
    return std::fabs(plane.a * point.x + plane.b * point.y + plane.c * point.z + plane.d);
}

std::vector<int> findPlaneInliers(const std::vector<PointXYZ> &points, const PlaneModel &plane, float threshold) {
    std::vector<int> inliers;
    inliers.reserve(points.size());
    if(!plane.valid) {
        return inliers;
    }
    for(size_t i = 0; i < points.size(); ++i) {
        if(pointToPlaneDistance(points[i], plane) < threshold) {
            inliers.push_back(static_cast<int>(i));
        }
    }
    return inliers;
}

bool planeLooksLikeGround(const PlaneModel &plane, const std::vector<PointXYZ> &points, const std::vector<int> &inliers) {
    if(!plane.valid || inliers.empty()) {
        return false;
    }

    float normalZ = std::fabs(plane.c);
    if(normalZ < GROUND_PLANE_MIN_NORMAL_Z) {
        return false;
    }

    double centerZ = 0.0;
    for(size_t i = 0; i < inliers.size(); ++i) {
        centerZ += points[inliers[i]].z;
    }
    centerZ /= static_cast<double>(inliers.size());

    std::vector<float> zValues;
    zValues.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        zValues.push_back(points[i].z);
    }

    float lowReference = computePercentile(zValues, 0.08f);
    return centerZ <= static_cast<double>(lowReference + GROUND_PLANE_HEIGHT_MARGIN_METERS);
}

std::vector<PlaneModel> detectDominantPlanes(const std::vector<PointXYZ> &points) {
    std::vector<PlaneModel> planes;
    if(points.size() < 100) {
        return planes;
    }

    std::vector<PointXYZ> working = points;
    std::mt19937          rng(42);
    for(int planeIdx = 0; planeIdx < MAX_PLANES_TO_REMOVE; ++planeIdx) {
        if(working.size() < 100) {
            break;
        }

        std::uniform_int_distribution<int> dist(0, static_cast<int>(working.size()) - 1);
        PlaneModel                         bestPlane;
        std::vector<int>                   bestInliers;
        for(int iter = 0; iter < RANSAC_ITERATIONS; ++iter) {
            int i0 = dist(rng);
            int i1 = dist(rng);
            int i2 = dist(rng);
            if(i0 == i1 || i0 == i2 || i1 == i2) {
                continue;
            }

            PlaneModel plane = fitPlaneFromPoints(working[i0], working[i1], working[i2]);
            if(!plane.valid) {
                continue;
            }

            std::vector<int> inliers = findPlaneInliers(working, plane, RANSAC_PLANE_DISTANCE_METERS);
            if(inliers.size() > bestInliers.size()) {
                bestPlane = plane;
                bestInliers.swap(inliers);
            }
        }

        if(!bestPlane.valid || bestInliers.size() < working.size() * MIN_PLANE_INLIER_RATIO) {
            break;
        }
        if(!planeLooksLikeGround(bestPlane, working, bestInliers)) {
            break;
        }

        planes.push_back(bestPlane);
        std::vector<bool> isInlier(working.size(), false);
        for(size_t i = 0; i < bestInliers.size(); ++i) {
            isInlier[bestInliers[i]] = true;
        }

        std::vector<PointXYZ> remaining;
        remaining.reserve(working.size() - bestInliers.size());
        for(size_t i = 0; i < working.size(); ++i) {
            if(!isInlier[i]) {
                remaining.push_back(working[i]);
            }
        }
        working.swap(remaining);
    }
    return planes;
}

std::vector<PointXYZ> removePlanes(const std::vector<PointXYZ> &points, const std::vector<PlaneModel> &planes, float threshold) {
    if(planes.empty()) {
        return points;
    }

    std::vector<PointXYZ> filtered;
    filtered.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        bool keep = true;
        for(size_t j = 0; j < planes.size(); ++j) {
            if(pointToPlaneDistance(points[i], planes[j]) < threshold) {
                keep = false;
                break;
            }
        }
        if(keep) {
            filtered.push_back(points[i]);
        }
    }
    return filtered;
}

float computeBimodalHeightThreshold(const std::vector<PointXYZ> &points) {
    if(points.empty()) {
        return FOREGROUND_Z_MIN_METERS;
    }

    float minZ = points[0].z;
    float maxZ = points[0].z;
    for(size_t i = 1; i < points.size(); ++i) {
        minZ = std::min(minZ, points[i].z);
        maxZ = std::max(maxZ, points[i].z);
    }

    float lowerClamp = std::max(minZ, FOREGROUND_Z_MIN_METERS);
    float upperClamp = std::min(maxZ, FOREGROUND_Z_MAX_METERS);
    if(upperClamp <= lowerClamp + 1e-4f) {
        return lowerClamp;
    }

    std::vector<int> hist(Z_THRESHOLD_HISTOGRAM_BINS, 0);
    float            binSize = (upperClamp - lowerClamp) / static_cast<float>(Z_THRESHOLD_HISTOGRAM_BINS);
    for(size_t i = 0; i < points.size(); ++i) {
        float z = points[i].z;
        if(z < lowerClamp || z > upperClamp) {
            continue;
        }
        int bin = static_cast<int>((z - lowerClamp) / binSize);
        if(bin >= Z_THRESHOLD_HISTOGRAM_BINS) {
            bin = Z_THRESHOLD_HISTOGRAM_BINS - 1;
        }
        hist[bin] += 1;
    }

    double total = 0.0;
    double weightedSum = 0.0;
    for(int i = 0; i < Z_THRESHOLD_HISTOGRAM_BINS; ++i) {
        total += hist[i];
        weightedSum += static_cast<double>(i) * static_cast<double>(hist[i]);
    }
    if(total <= 0.0) {
        return lowerClamp;
    }

    double sumBackground = 0.0;
    double weightBackground = 0.0;
    double maxVariance = -1.0;
    int    bestBin = 0;
    for(int i = 0; i < Z_THRESHOLD_HISTOGRAM_BINS; ++i) {
        weightBackground += hist[i];
        if(weightBackground <= 0.0) {
            continue;
        }

        double weightForeground = total - weightBackground;
        if(weightForeground <= 0.0) {
            break;
        }

        sumBackground += static_cast<double>(i) * static_cast<double>(hist[i]);
        double meanBackground = sumBackground / weightBackground;
        double meanForeground = (weightedSum - sumBackground) / weightForeground;
        double betweenVariance = weightBackground * weightForeground * (meanBackground - meanForeground) * (meanBackground - meanForeground);
        if(betweenVariance > maxVariance) {
            maxVariance = betweenVariance;
            bestBin = i;
        }
    }

    float threshold = lowerClamp + (static_cast<float>(bestBin) + 0.5f) * binSize;
    return std::max(lowerClamp, std::min(threshold, upperClamp));
}

std::vector<PointXYZ> segmentForegroundByHeight(const std::vector<PointXYZ> &points) {
    if(points.empty()) {
        return points;
    }

    float threshold = computeBimodalHeightThreshold(points);
    std::vector<PointXYZ> foreground;
    foreground.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        if(points[i].z >= threshold) {
            foreground.push_back(points[i]);
        }
    }
    return foreground;
}

float computePercentile(std::vector<float> values, float q) {
    if(values.empty()) {
        return 0.0f;
    }

    q = std::max(0.0f, std::min(1.0f, q));
    std::sort(values.begin(), values.end());
    float position = q * static_cast<float>(values.size() - 1);
    int   lower = static_cast<int>(std::floor(position));
    int   upper = static_cast<int>(std::ceil(position));
    if(lower == upper) {
        return values[lower];
    }

    float weight = position - static_cast<float>(lower);
    return values[lower] * (1.0f - weight) + values[upper] * weight;
}

std::vector<PointXYZ> cropPointCloudToBounds(const std::vector<PointXYZ> &points, const cv::Vec3f &minBound, const cv::Vec3f &maxBound) {
    std::vector<PointXYZ> cropped;
    cropped.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        const PointXYZ &point = points[i];
        if(point.x >= minBound[0] && point.x <= maxBound[0] && point.y >= minBound[1] && point.y <= maxBound[1] && point.z >= minBound[2]
           && point.z <= maxBound[2]) {
            cropped.push_back(point);
        }
    }
    return cropped;
}

std::vector<PointXYZ> trimPointCloudByPCAEnvelope(const std::vector<PointXYZ> &points) {
    if(points.size() < 300) {
        return points;
    }

    std::vector<PointXYZ> referencePoints = voxelDownsample(points, WORLD_CLOUD_VOXEL_SIZE_METERS);
    if(referencePoints.size() < 120) {
        return points;
    }

    cv::Mat samples(static_cast<int>(referencePoints.size()), 3, CV_32F);
    for(size_t i = 0; i < referencePoints.size(); ++i) {
        samples.at<float>(static_cast<int>(i), 0) = referencePoints[i].x;
        samples.at<float>(static_cast<int>(i), 1) = referencePoints[i].y;
        samples.at<float>(static_cast<int>(i), 2) = referencePoints[i].z;
    }

    cv::PCA pca(samples, cv::Mat(), cv::PCA::DATA_AS_ROW);
    if(pca.eigenvectors.rows < 3 || pca.mean.cols < 3) {
        return points;
    }

    cv::Vec3f mean(pca.mean.at<float>(0, 0), pca.mean.at<float>(0, 1), pca.mean.at<float>(0, 2));
    cv::Vec3f axis0(pca.eigenvectors.at<float>(0, 0), pca.eigenvectors.at<float>(0, 1), pca.eigenvectors.at<float>(0, 2));
    cv::Vec3f axis1(pca.eigenvectors.at<float>(1, 0), pca.eigenvectors.at<float>(1, 1), pca.eigenvectors.at<float>(1, 2));
    cv::Vec3f axis2(pca.eigenvectors.at<float>(2, 0), pca.eigenvectors.at<float>(2, 1), pca.eigenvectors.at<float>(2, 2));

    std::vector<float> proj0;
    std::vector<float> proj1;
    std::vector<float> proj2;
    proj0.reserve(referencePoints.size());
    proj1.reserve(referencePoints.size());
    proj2.reserve(referencePoints.size());
    for(size_t i = 0; i < referencePoints.size(); ++i) {
        cv::Vec3f delta(referencePoints[i].x - mean[0], referencePoints[i].y - mean[1], referencePoints[i].z - mean[2]);
        proj0.push_back(delta.dot(axis0));
        proj1.push_back(delta.dot(axis1));
        proj2.push_back(delta.dot(axis2));
    }

    float min0 = computePercentile(proj0, PCA_TRIM_MAJOR_PERCENT) - PCA_TRIM_MAJOR_MARGIN_METERS;
    float max0 = computePercentile(proj0, 1.0f - PCA_TRIM_MAJOR_PERCENT) + PCA_TRIM_MAJOR_MARGIN_METERS;
    float min1 = computePercentile(proj1, PCA_TRIM_MINOR_PERCENT) - PCA_TRIM_MINOR_MARGIN_METERS;
    float max1 = computePercentile(proj1, 1.0f - PCA_TRIM_MINOR_PERCENT) + PCA_TRIM_MINOR_MARGIN_METERS;
    float min2 = computePercentile(proj2, PCA_TRIM_MINOR_PERCENT) - PCA_TRIM_MINOR_MARGIN_METERS;
    float max2 = computePercentile(proj2, 1.0f - PCA_TRIM_MINOR_PERCENT) + PCA_TRIM_MINOR_MARGIN_METERS;

    std::vector<PointXYZ> trimmed;
    trimmed.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        cv::Vec3f delta(points[i].x - mean[0], points[i].y - mean[1], points[i].z - mean[2]);
        float p0 = delta.dot(axis0);
        float p1 = delta.dot(axis1);
        float p2 = delta.dot(axis2);
        if(p0 >= min0 && p0 <= max0 && p1 >= min1 && p1 <= max1 && p2 >= min2 && p2 <= max2) {
            trimmed.push_back(points[i]);
        }
    }

    if(trimmed.size() < points.size() * 0.65f) {
        return points;
    }
    return trimmed;
}

ClusterSelection findPrimaryCluster(const std::vector<PointXYZ> &points, float clusterVoxelSize = CLUSTER_VOXEL_SIZE_METERS) {
    ClusterSelection selection;
    if(points.empty()) {
        return selection;
    }

    std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash> voxelMembers;
    voxelMembers.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        voxelMembers[makeVoxelKey(points[i], clusterVoxelSize)].push_back(static_cast<int>(i));
    }

    std::unordered_set<VoxelKey, VoxelKeyHash> visited;
    visited.reserve(voxelMembers.size());
    cv::Vec3f roiCenter = 0.5f * (WORLD_CROP_MIN_METERS + WORLD_CROP_MAX_METERS);
    float     bestScore = -std::numeric_limits<float>::max();

    for(std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash>::const_iterator it = voxelMembers.begin(); it != voxelMembers.end(); ++it) {
        if(visited.count(it->first) != 0) {
            continue;
        }

        std::queue<VoxelKey> queue;
        queue.push(it->first);
        visited.insert(it->first);

        std::vector<int> pointIndices;
        std::vector<VoxelKey> clusterVoxels;
        while(!queue.empty()) {
            VoxelKey cur = queue.front();
            queue.pop();
            clusterVoxels.push_back(cur);

            std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash>::const_iterator memberIt = voxelMembers.find(cur);
            if(memberIt != voxelMembers.end()) {
                pointIndices.insert(pointIndices.end(), memberIt->second.begin(), memberIt->second.end());
            }

            for(int dx = -1; dx <= 1; ++dx) {
                for(int dy = -1; dy <= 1; ++dy) {
                    for(int dz = -1; dz <= 1; ++dz) {
                        VoxelKey neighbor = { cur.x + dx, cur.y + dy, cur.z + dz };
                        if(voxelMembers.count(neighbor) == 0 || visited.count(neighbor) != 0) {
                            continue;
                        }
                        visited.insert(neighbor);
                        queue.push(neighbor);
                    }
                }
            }
        }

        if(pointIndices.size() < 60) {
            continue;
        }

        float limit = std::numeric_limits<float>::max();
        cv::Vec3f minBound(limit, limit, limit);
        cv::Vec3f maxBound(-limit, -limit, -limit);
        cv::Vec3f centroid(0.0f, 0.0f, 0.0f);
        for(size_t i = 0; i < pointIndices.size(); ++i) {
            const PointXYZ &point = points[pointIndices[i]];
            minBound[0] = std::min(minBound[0], point.x);
            minBound[1] = std::min(minBound[1], point.y);
            minBound[2] = std::min(minBound[2], point.z);
            maxBound[0] = std::max(maxBound[0], point.x);
            maxBound[1] = std::max(maxBound[1], point.y);
            maxBound[2] = std::max(maxBound[2], point.z);
            centroid += cv::Vec3f(point.x, point.y, point.z);
        }
        centroid *= (1.0f / static_cast<float>(pointIndices.size()));

        cv::Vec3f extent = maxBound - minBound;
        if(extent[0] < 0.2f || extent[1] < 0.2f || extent[2] < 0.2f) {
            continue;
        }

        float centerPenalty = cv::norm(centroid - roiCenter);
        float flatPenalty = (extent[2] < 0.25f) ? 1200.0f : 0.0f;
        float score = static_cast<float>(pointIndices.size()) - 45.0f * centerPenalty - flatPenalty;
        if(score > bestScore) {
            bestScore = score;
            selection.minBound = minBound;
            selection.maxBound = maxBound;
            selection.centroid = centroid;
            selection.clusterVoxels = clusterVoxels;
            selection.valid = true;
        }
    }
    return selection;
}

std::vector<PointXYZ> extractPointsFromClusterVoxels(const std::vector<PointXYZ> &points, const std::vector<VoxelKey> &clusterVoxels, float voxelSize, int dilation) {
    if(points.empty() || clusterVoxels.empty()) {
        return std::vector<PointXYZ>();
    }

    std::unordered_set<VoxelKey, VoxelKeyHash> selected;
    selected.reserve(clusterVoxels.size() * 4);
    for(size_t i = 0; i < clusterVoxels.size(); ++i) {
        const VoxelKey &key = clusterVoxels[i];
        for(int dx = -dilation; dx <= dilation; ++dx) {
            for(int dy = -dilation; dy <= dilation; ++dy) {
                for(int dz = -dilation; dz <= dilation; ++dz) {
                    selected.insert(VoxelKey{ key.x + dx, key.y + dy, key.z + dz });
                }
            }
        }
    }

    std::vector<PointXYZ> extracted;
    extracted.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        if(selected.count(makeVoxelKey(points[i], voxelSize)) != 0) {
            extracted.push_back(points[i]);
        }
    }
    return extracted;
}

std::vector<PointXYZ> keepLargestBodyLikeCluster(const std::vector<PointXYZ> &points, float voxelSize) {
    if(points.size() < 200) {
        return points;
    }

    std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash> voxelMembers;
    voxelMembers.reserve(points.size());
    for(size_t i = 0; i < points.size(); ++i) {
        voxelMembers[makeVoxelKey(points[i], voxelSize)].push_back(static_cast<int>(i));
    }

    std::unordered_set<VoxelKey, VoxelKeyHash> visited;
    visited.reserve(voxelMembers.size());

    float                   bestScore = -std::numeric_limits<float>::max();
    std::vector<VoxelKey>   bestClusterVoxels;
    size_t                  bestPointCount = 0;
    for(std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash>::const_iterator it = voxelMembers.begin(); it != voxelMembers.end(); ++it) {
        if(visited.count(it->first) != 0) {
            continue;
        }

        std::queue<VoxelKey> queue;
        queue.push(it->first);
        visited.insert(it->first);

        std::vector<int> pointIndices;
        std::vector<VoxelKey> clusterVoxels;
        while(!queue.empty()) {
            VoxelKey cur = queue.front();
            queue.pop();
            clusterVoxels.push_back(cur);

            std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash>::const_iterator memberIt = voxelMembers.find(cur);
            if(memberIt != voxelMembers.end()) {
                pointIndices.insert(pointIndices.end(), memberIt->second.begin(), memberIt->second.end());
            }

            for(int dx = -1; dx <= 1; ++dx) {
                for(int dy = -1; dy <= 1; ++dy) {
                    for(int dz = -1; dz <= 1; ++dz) {
                        VoxelKey neighbor = { cur.x + dx, cur.y + dy, cur.z + dz };
                        if(voxelMembers.count(neighbor) == 0 || visited.count(neighbor) != 0) {
                            continue;
                        }
                        visited.insert(neighbor);
                        queue.push(neighbor);
                    }
                }
            }
        }

        if(pointIndices.size() < 100) {
            continue;
        }

        float limit = std::numeric_limits<float>::max();
        cv::Vec3f minBound(limit, limit, limit);
        cv::Vec3f maxBound(-limit, -limit, -limit);
        for(size_t i = 0; i < pointIndices.size(); ++i) {
            const PointXYZ &point = points[pointIndices[i]];
            minBound[0] = std::min(minBound[0], point.x);
            minBound[1] = std::min(minBound[1], point.y);
            minBound[2] = std::min(minBound[2], point.z);
            maxBound[0] = std::max(maxBound[0], point.x);
            maxBound[1] = std::max(maxBound[1], point.y);
            maxBound[2] = std::max(maxBound[2], point.z);
        }

        cv::Vec3f extent = maxBound - minBound;
        float lengthAxis = std::max(extent[0], std::max(extent[1], extent[2]));
        float thickness = extent[0] + extent[1] + extent[2] - lengthAxis;
        float score = static_cast<float>(pointIndices.size());

        // 猪体更接近“长宽高都占一定比例”的厚实簇，而前柱更像细长线状簇。
        score *= std::max(0.15f, extent[0]);
        score /= std::max(0.18f, thickness);

        if(extent[0] < 0.65f) {
            score *= 0.18f;
        }
        if(extent[1] > 1.15f && extent[1] > extent[0] * 1.35f) {
            score *= 0.12f;
        }
        if(extent[2] > 1.0f && extent[2] > extent[0] * 1.2f) {
            score *= 0.35f;
        }
        if(pointIndices.size() < 180000) {
            score *= 0.35f;
        }

        if(score > bestScore) {
            bestScore = score;
            bestClusterVoxels = clusterVoxels;
            bestPointCount = pointIndices.size();
        }
    }

    if(bestClusterVoxels.empty()) {
        return points;
    }

    std::vector<PointXYZ> kept = extractPointsFromClusterVoxels(points, bestClusterVoxels, voxelSize, 0);
    if(kept.size() < points.size() * 0.18f || bestPointCount < 100) {
        return points;
    }
    return kept;
}

std::vector<PointXYZ> filterPigPointCloud(const std::vector<PointXYZ> &rawPoints) {
    std::vector<PointXYZ> working = cropToWorld(rawPoints);
    std::cout << "[1] World crop: " << working.size() << " points\n";

    std::vector<PointXYZ> coarsePoints = voxelDownsample(working, WORLD_CLOUD_VOXEL_SIZE_METERS);
    coarsePoints = densityFilterByVoxelNeighborhood(coarsePoints, DENSITY_FILTER_VOXEL_SIZE_METERS, COARSE_FILTER_MIN_NEIGHBOR_POINTS);
    std::cout << "[2] Coarse filter: " << coarsePoints.size() << " points\n";

    std::vector<PlaneModel> planes = detectDominantPlanes(coarsePoints);
    std::vector<PointXYZ>   coarseNoPlane = removePlanes(coarsePoints, planes, RANSAC_PLANE_DISTANCE_METERS);
    std::cout << "[3] Ground removal: " << coarseNoPlane.size() << " points, planes=" << planes.size() << "\n";

    std::vector<PointXYZ> coarseForeground = segmentForegroundByHeight(coarseNoPlane);
    if(coarseForeground.size() >= std::max<size_t>(200, coarseNoPlane.size() / 4)) {
        coarseNoPlane.swap(coarseForeground);
    }
    std::cout << "[4] Foreground keep: " << coarseNoPlane.size() << " points\n";

    ClusterSelection primaryCluster = findPrimaryCluster(coarseNoPlane);
    std::vector<PointXYZ> fullNoPlane = removePlanes(working, planes, RANSAC_PLANE_DISTANCE_METERS);
    if(!primaryCluster.valid) {
        std::cout << "[5] Primary cluster not found, fallback to no-plane cloud\n";
        return densityFilterByVoxelNeighborhood(fullNoPlane, DENSITY_FILTER_VOXEL_SIZE_METERS, FINE_FILTER_MIN_NEIGHBOR_POINTS);
    }

    cv::Vec3f minBound = primaryCluster.minBound - cv::Vec3f(CLUSTER_BBOX_PADDING_METERS, CLUSTER_BBOX_PADDING_METERS, CLUSTER_BBOX_PADDING_METERS);
    cv::Vec3f maxBound = primaryCluster.maxBound + cv::Vec3f(CLUSTER_BBOX_PADDING_METERS, CLUSTER_BBOX_PADDING_METERS, CLUSTER_BBOX_PADDING_METERS);
    std::vector<PointXYZ> pigPoints = cropPointCloudToBounds(fullNoPlane, minBound, maxBound);
    std::cout << "[5] Primary cluster crop: " << pigPoints.size() << " points\n";

    std::vector<PointXYZ> heightForeground = segmentForegroundByHeight(pigPoints);
    if(heightForeground.size() >= pigPoints.size() * 0.35f) {
        pigPoints.swap(heightForeground);
    }
    std::cout << "[6] Height refine: " << pigPoints.size() << " points\n";

    pigPoints = densityFilterByVoxelNeighborhood(pigPoints, DENSITY_FILTER_VOXEL_SIZE_METERS, FINE_FILTER_MIN_NEIGHBOR_POINTS);
    std::cout << "[7] Density refine: " << pigPoints.size() << " points\n";

    pigPoints = keepLargestBodyLikeCluster(pigPoints, REFINE_CLUSTER_VOXEL_SIZE_METERS);
    std::cout << "[8] Euclidean cluster keep: " << pigPoints.size() << " points\n";

    pigPoints = trimPointCloudByPCAEnvelope(pigPoints);
    pigPoints = densityFilterByVoxelNeighborhood(pigPoints, DENSITY_FILTER_VOXEL_SIZE_METERS, FINE_FILTER_MIN_NEIGHBOR_POINTS);
    std::cout << "[9] PCA trim refine: " << pigPoints.size() << " points\n";

    pigPoints = keepLargestBodyLikeCluster(pigPoints, REFINE_CLUSTER_VOXEL_SIZE_METERS);
    std::cout << "[10] Final Euclidean cluster keep: " << pigPoints.size() << " points\n";

    std::vector<PointXYZ> refinedCoarse = voxelDownsample(pigPoints, WORLD_CLOUD_VOXEL_SIZE_METERS);
    ClusterSelection refinedCluster = findPrimaryCluster(refinedCoarse);
    if(refinedCluster.valid) {
        cv::Vec3f refinedMin = refinedCluster.minBound - cv::Vec3f(0.06f, 0.06f, 0.06f);
        cv::Vec3f refinedMax = refinedCluster.maxBound + cv::Vec3f(0.06f, 0.06f, 0.06f);
        std::vector<PointXYZ> refinedPoints = cropPointCloudToBounds(pigPoints, refinedMin, refinedMax);
        if(refinedPoints.size() >= pigPoints.size() * 0.6f) {
            pigPoints.swap(refinedPoints);
        }
    }
    std::cout << "[11] Final points: " << pigPoints.size() << "\n";
    return pigPoints;
}

std::vector<PointXYZ> applyPreferredPigDenoiseRecipe(const std::vector<PointXYZ> &pigPoints) {
    if(pigPoints.empty()) {
        return pigPoints;
    }

    std::vector<PointXYZ> working = exactRadiusOutlierRemoval(
        pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_STRONG_RADIUS_METERS, EXACT_ROR_STRONG_MIN_NEIGHBORS);
    if(working.size() < pigPoints.size() * 0.55f) {
        working = exactRadiusOutlierRemoval(pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_RADIUS_METERS, EXACT_ROR_MIN_NEIGHBORS);
    }
    std::cout << "[12] Denoise exact ROR: " << working.size() << " points\n";

    std::vector<PointXYZ> tangentCull =
        tangentPlaneResidualCullCustom(working, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS, 0.0019f, 1.55f);
    if(tangentCull.size() >= working.size() * 0.72f) {
        working.swap(tangentCull);
    }
    std::cout << "[13] Denoise tangent cull: " << working.size() << " points\n";

    std::vector<PointXYZ> bilateral = bilateralNormalSmoothPointCloud(working, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS);
    if(!bilateral.empty()) {
        working.swap(bilateral);
    }
    std::cout << "[14] Denoise bilateral normal: " << working.size() << " points\n";

    std::vector<PointXYZ> statFiltered = statisticalOutlierFilterApprox(working, 0.016f, 12, 0.82f);
    if(statFiltered.size() >= working.size() * 0.78f) {
        working.swap(statFiltered);
    }
    std::cout << "[15] Denoise statistical refine: " << working.size() << " points\n";

    std::vector<PointXYZ> clustered = keepLargestBodyLikeCluster(working, REFINE_CLUSTER_VOXEL_SIZE_METERS);
    if(clustered.size() >= working.size() * 0.80f) {
        working.swap(clustered);
    }
    std::cout << "[16] Denoise body cluster keep: " << working.size() << " points\n";

    return working;
}

std::vector<PointXYZ> applyMethodByName(const std::string &method, const std::vector<PointXYZ> &pigPoints) {
    if(method == "base_filtered") {
        return pigPoints;
    }
    if(method == "preferred_surface_denoise") {
        return applyPreferredPigDenoiseRecipe(pigPoints);
    }
    if(method == "statistical") {
        return statisticalOutlierFilterApprox(pigPoints, 0.02f, 14, 1.0f);
    }
    if(method == "radius") {
        return exactRadiusOutlierRemoval(pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_RADIUS_METERS, EXACT_ROR_MIN_NEIGHBORS);
    }
    if(method == "radius_strong") {
        return exactRadiusOutlierRemoval(pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_STRONG_RADIUS_METERS, EXACT_ROR_STRONG_MIN_NEIGHBORS);
    }
    if(method == "radius_n100") {
        return exactRadiusOutlierRemoval(pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_RADIUS_METERS, 100);
    }
    if(method == "radius_n500") {
        return exactRadiusOutlierRemoval(pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_RADIUS_METERS, 500);
    }
    if(method == "radius_n1000") {
        return exactRadiusOutlierRemoval(pigPoints, EXACT_ROR_VOXEL_SIZE_METERS, EXACT_ROR_RADIUS_METERS, 1000);
    }
    if(method == "voxel") {
        return voxelDownsample(pigPoints, 0.0045f);
    }
    if(method == "radius_downsample") {
        return radiusDownsample(pigPoints, 0.0048f);
    }
    if(method == "random_downsample") {
        return randomDownsample(pigPoints, 0.35f, 42u);
    }
    if(method == "voxel_statistical") {
        std::vector<PointXYZ> down = voxelDownsample(pigPoints, 0.0045f);
        return statisticalOutlierFilterApprox(down, 0.02f, 14, 1.0f);
    }
    if(method == "pcl_sor") {
        return pclStatisticalOutlierRemoval(pigPoints, 24, 0.9);
    }
    if(method == "pcl_ror") {
        return pclRadiusOutlierRemoval(pigPoints, 0.018, 10);
    }
    if(method == "pcl_sor_ror_mls") {
        return pclSorRorMlsPipeline(pigPoints, 40, 0.8, 0.018, 10, 0.018, 2);
    }
    if(method == "bilateral_normal") {
        return bilateralNormalSmoothPointCloud(pigPoints, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS);
    }
    if(method == "normal_median") {
        std::vector<PointXYZ> tangentCull = tangentPlaneResidualCull(pigPoints, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS);
        return normalMedianDenoisePointCloud(tangentCull, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS);
    }
    if(method == "mls_lite") {
        std::vector<PointXYZ> tangentCull = tangentPlaneResidualCull(pigPoints, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS);
        return movingLeastSquaresLite(tangentCull, EDGE_PRESERVING_NEIGHBOR_VOXEL_SIZE, EDGE_PRESERVING_NEIGHBOR_RADIUS);
    }
    return std::vector<PointXYZ>();
}

void printSupportedMethods() {
    std::cout << "Supported methods:\n"
              << "  base_filtered\n"
              << "  preferred_surface_denoise\n"
              << "  statistical\n"
              << "  radius\n"
              << "  radius_strong\n"
              << "  radius_n100\n"
              << "  radius_n500\n"
              << "  radius_n1000\n"
              << "  voxel\n"
              << "  radius_downsample\n"
              << "  random_downsample\n"
              << "  voxel_statistical\n"
              << "  pcl_sor\n"
              << "  pcl_ror\n"
              << "  pcl_sor_ror_mls\n"
              << "  bilateral_normal\n"
              << "  normal_median\n"
              << "  mls_lite\n";
}

} // namespace

int main(int argc, char **argv) {
    std::string inputPath = "data/merged_pointcloud/00000_merged_raw.pcd";
    std::string outputPath;
    std::string method = "preferred_surface_denoise";

    if(argc >= 2) {
        inputPath = argv[1];
    }
    if(argc >= 3) {
        outputPath = argv[2];
    }
    else {
        outputPath = deriveDefaultOutputPath(inputPath);
    }
    if(argc >= 4) {
        method = argv[3];
    }

    std::cout << "Input : " << inputPath << "\n";
    std::cout << "Output: " << outputPath << "\n";
    std::cout << "Method: " << method << "\n";

    std::vector<PointXYZ> rawPoints;
    std::string           error;
    if(!loadPCD(inputPath, rawPoints, error)) {
        std::cerr << "[Error] " << error << "\n";
        return 1;
    }
    std::cout << "[0] Loaded raw points: " << rawPoints.size() << "\n";

    std::vector<PointXYZ> pigPoints = filterPigPointCloud(rawPoints);
    if(pigPoints.empty()) {
        std::cerr << "[Error] Filtered point cloud is empty, output not written\n";
        return 2;
    }

    std::vector<PointXYZ> outputPoints = applyMethodByName(method, pigPoints);
    if(outputPoints.empty()) {
        std::cerr << "[Error] Unsupported method or empty result: " << method << "\n";
        printSupportedMethods();
        return 2;
    }

    if(!savePCD(outputPath, outputPoints, error)) {
        std::cerr << "[Error] " << error << "\n";
        return 3;
    }

    std::cout << "Saved filtered point cloud to: " << outputPath << "\n";
    return 0;
}
