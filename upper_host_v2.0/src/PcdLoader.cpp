#include "PcdLoader.h"

#include <QFile>
#include <QFileInfo>
#include <QTextStream>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {

struct FieldInfo {
    QString name;
    int size = 4;
    QString type = "F";
    int count = 1;
    int offset = 0;
};

QStringList splitWords(const QString& line) {
    return line.simplified().split(' ', Qt::SkipEmptyParts);
}

float readFloat(const char* ptr) {
    float value = 0.0f;
    std::memcpy(&value, ptr, sizeof(float));
    return value;
}

std::uint32_t readUInt32(const char* ptr) {
    std::uint32_t value = 0;
    std::memcpy(&value, ptr, sizeof(std::uint32_t));
    return value;
}

QColor colorFromPackedRgb(std::uint32_t packed) {
    const int r = static_cast<int>((packed >> 16) & 0xff);
    const int g = static_cast<int>((packed >> 8) & 0xff);
    const int b = static_cast<int>(packed & 0xff);
    return QColor(r, g, b);
}

QColor heightColor(float z, float minZ, float maxZ) {
    const float denom = std::max(1.0e-6f, maxZ - minZ);
    const float t = std::clamp((z - minZ) / denom, 0.0f, 1.0f);
    return QColor::fromHsvF(0.58f - 0.42f * t, 0.72f, 0.95f);
}

} // namespace

PointCloud PcdLoader::load(const QString& filePath) {
    QFile file(filePath);
    if(!file.open(QIODevice::ReadOnly)) {
        throw std::runtime_error(("Cannot open PCD: " + filePath).toStdString());
    }

    QStringList fieldNames;
    QList<int> sizes;
    QStringList types;
    QList<int> counts;
    int points = 0;
    QString dataMode;

    while(!file.atEnd()) {
        const QByteArray rawLine = file.readLine();
        const QString line = QString::fromLatin1(rawLine).trimmed();
        if(line.isEmpty() || line.startsWith('#')) {
            continue;
        }

        const QStringList parts = splitWords(line);
        if(parts.isEmpty()) {
            continue;
        }

        const QString key = parts[0].toUpper();
        if(key == "FIELDS") {
            fieldNames = parts.mid(1);
        } else if(key == "SIZE") {
            sizes.clear();
            for(const QString& value : parts.mid(1)) {
                sizes.push_back(value.toInt());
            }
        } else if(key == "TYPE") {
            types = parts.mid(1);
        } else if(key == "COUNT") {
            counts.clear();
            for(const QString& value : parts.mid(1)) {
                counts.push_back(value.toInt());
            }
        } else if(key == "POINTS" && parts.size() > 1) {
            points = parts[1].toInt();
        } else if(key == "WIDTH" && points == 0 && parts.size() > 1) {
            points = parts[1].toInt();
        } else if(key == "DATA" && parts.size() > 1) {
            dataMode = parts[1].toLower();
            break;
        }
    }

    if(fieldNames.isEmpty() || dataMode.isEmpty() || points <= 0) {
        throw std::runtime_error("Unsupported or incomplete PCD header.");
    }

    while(sizes.size() < fieldNames.size()) {
        sizes.push_back(4);
    }
    while(types.size() < fieldNames.size()) {
        types.push_back("F");
    }
    while(counts.size() < fieldNames.size()) {
        counts.push_back(1);
    }

    QList<FieldInfo> fields;
    int pointStep = 0;
    for(int i = 0; i < fieldNames.size(); ++i) {
        FieldInfo info;
        info.name = fieldNames[i].toLower();
        info.size = sizes[i];
        info.type = types[i].toUpper();
        info.count = counts[i];
        info.offset = pointStep;
        pointStep += info.size * info.count;
        fields.push_back(info);
    }

    const auto findField = [&](const QString& name) -> int {
        for(int i = 0; i < fields.size(); ++i) {
            if(fields[i].name == name) {
                return i;
            }
        }
        return -1;
    };

    const int ix = findField("x");
    const int iy = findField("y");
    const int iz = findField("z");
    const int irgb = findField("rgb") >= 0 ? findField("rgb") : findField("rgba");
    if(ix < 0 || iy < 0 || iz < 0) {
        throw std::runtime_error("PCD must contain x/y/z fields.");
    }

    PointCloud cloud;
    cloud.sourcePath = QFileInfo(filePath).absoluteFilePath();
    cloud.points.reserve(static_cast<std::size_t>(points));

    float minZ = std::numeric_limits<float>::max();
    float maxZ = std::numeric_limits<float>::lowest();

    if(dataMode == "ascii") {
        QTextStream stream(&file);
        for(int row = 0; row < points && !stream.atEnd(); ++row) {
            const QString line = stream.readLine().trimmed();
            if(line.isEmpty()) {
                --row;
                continue;
            }

            const QStringList values = splitWords(line);
            if(values.size() < fieldNames.size()) {
                continue;
            }

            PointXYZRGB p;
            p.x = values[ix].toFloat();
            p.y = values[iy].toFloat();
            p.z = values[iz].toFloat();
            if(irgb >= 0 && irgb < values.size()) {
                bool ok = false;
                const std::uint32_t packed = values[irgb].toUInt(&ok);
                if(ok) {
                    p.color = colorFromPackedRgb(packed);
                }
            }
            minZ = std::min(minZ, p.z);
            maxZ = std::max(maxZ, p.z);
            cloud.points.push_back(p);
        }
    } else if(dataMode == "binary") {
        const QByteArray data = file.read(static_cast<qint64>(points) * pointStep);
        const int available = std::min(points, static_cast<int>(data.size() / pointStep));
        for(int row = 0; row < available; ++row) {
            const char* base = data.constData() + row * pointStep;
            PointXYZRGB p;
            p.x = readFloat(base + fields[ix].offset);
            p.y = readFloat(base + fields[iy].offset);
            p.z = readFloat(base + fields[iz].offset);

            if(irgb >= 0) {
                if(fields[irgb].size == 4) {
                    p.color = colorFromPackedRgb(readUInt32(base + fields[irgb].offset));
                }
            }

            minZ = std::min(minZ, p.z);
            maxZ = std::max(maxZ, p.z);
            cloud.points.push_back(p);
        }
    } else {
        throw std::runtime_error("Only ASCII and binary PCD are supported in this prototype.");
    }

    const bool hasRgb = irgb >= 0;
    if(!hasRgb) {
        for(PointXYZRGB& p : cloud.points) {
            p.color = heightColor(p.z, minZ, maxZ);
        }
    }

    return cloud;
}
